//! The beam: mesh, masses, clamp, and both solvers.

use alloc::vec;
use alloc::vec::Vec;

use femto_core::boundary::DofMask;
use femto_core::material::LinearIsotropic;
use femto_core::mesh::MeshView;
use femto_dynamics::material::Corotational;
use femto_dynamics::{ElasticBody, Newton, NewtonConfig, StaticProblem, gravity_load, lumped_mass};
use femto_pd::{Constraints, Error, Nodes, Pd, PdConfig, Pin, Strain, Vec3, Workspace};
use temper_core::{Budget, StopReason};

/// Gravitational acceleration, in metres per second squared, along negative y.
const GRAVITY: f64 = 9.81;

/// Frame length, in seconds.
pub const FRAME: f64 = 1.0 / 60.0;

/// The frame after which [`Settling::early`] is recorded: a quarter of a second in.
pub const EARLY_FRAME: u32 = 15;

/// The six tetrahedra of a unit cube around its main diagonal; corners `x + 2 y + 4 z`.
const KUHN: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

/// A beam of `cubes` cubes along x with a square cross-section of one cube, clamped at
/// `x = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Beam {
    /// Rest positions, in metres.
    nodes: Vec<Vec3<f64>>,
    /// Positively oriented tetrahedra.
    cells: Vec<[u32; 4]>,
    /// Lumped node masses, in kilograms.
    masses: Vec<f64>,
    /// Nodes on the clamped face.
    clamped: Vec<usize>,
    /// Young's modulus, in pascals.
    young: f64,
}

/// The projective dynamics constraints of a [`Beam`].
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// One as-rigid-as-possible strain per tetrahedron.
    pub strains: Vec<Strain<f64>>,
    /// One stiff pin per clamped node.
    pub pins: Vec<Pin<f64>>,
}

/// What a projective dynamics run to rest produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settling {
    /// Downward deflection of the tip at the end, in metres.
    pub deflection: f64,
    /// Downward deflection of the tip after [`EARLY_FRAME`] frames, during the first
    /// swing, in metres. Zero if the run is shorter.
    pub early: f64,
    /// Highest node speed at the end, in metres per second.
    pub top_speed: f64,
    /// Frames run.
    pub frames: u32,
    /// Fewest local-global iterations any frame took.
    pub min_iterations: u32,
    /// Most work units any frame spent.
    pub max_work: u64,
}

/// Converts a small count to a float.
fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("beam sizes fit into 32 bits"))
}

impl Beam {
    /// A beam of `cubes` cubes of edge `edge` metres, density `density` kg/m^3 and
    /// Young's modulus `young` Pa.
    ///
    /// # Panics
    ///
    /// Panics if the lumped masses cannot be computed, which a valid block rules out.
    #[must_use]
    pub fn new(cubes: usize, edge: f64, density: f64, young: f64) -> Self {
        let node = |x: usize, y: usize, z: usize| x + (cubes + 1) * (y + 2 * z);
        let nodes: Vec<Vec3<f64>> = (0..(cubes + 1) * 4)
            .map(|k| {
                let (x, rest) = (k % (cubes + 1), k / (cubes + 1));
                [
                    edge * count(x),
                    edge * count(rest % 2),
                    edge * count(rest / 2),
                ]
            })
            .collect();
        let cells = (0..cubes)
            .flat_map(|cube| {
                let corner = move |c: usize| node(cube + (c & 1), c >> 1 & 1, c >> 2 & 1);
                KUHN.map(|tet| tet.map(|c| u32::try_from(corner(c)).expect("small mesh")))
            })
            .map(|cell| oriented(&nodes, cell))
            .collect::<Vec<_>>();
        let mut dof_masses = vec![0.0; 3 * nodes.len()];
        lumped_mass(
            &MeshView::new(&nodes, &cells).expect("the block is a valid mesh"),
            density,
            &mut dof_masses,
        )
        .expect("one mass per degree of freedom");
        let masses = dof_masses.iter().step_by(3).copied().collect();
        let clamped = (0..nodes.len()).filter(|&n| nodes[n][0] == 0.0).collect();

        Self {
            nodes,
            cells,
            masses,
            clamped,
            young,
        }
    }

    /// Index of a node at the free end, on the bottom edge.
    #[must_use]
    pub fn tip(&self) -> usize {
        self.nodes.len() / 4 - 1
    }

    /// Number of tetrahedra.
    #[must_use]
    pub fn tetrahedra(&self) -> usize {
        self.cells.len()
    }

    /// The static tip deflection from `femto-dynamics`: Newton on the corotational energy
    /// with Poisson's ratio zero, minus the work of gravity, with the clamped face fixed.
    ///
    /// # Errors
    ///
    /// Any error of the Newton solve, and [`Error::LineSearchFailed`] if it does not
    /// converge.
    pub fn reference_deflection(&self) -> Result<f64, Error> {
        let mesh = MeshView::new(&self.nodes, &self.cells)?;
        let material = Corotational::new(&LinearIsotropic::from_young_poisson(self.young, 0.0)?);
        let body = ElasticBody::new(mesh, material);
        let dof_masses: Vec<f64> = self.masses.iter().flat_map(|&m| [m; 3]).collect();
        let mut load = vec![0.0; dof_masses.len()];
        gravity_load(&dof_masses, [0.0, -GRAVITY, 0.0], &mut load)?;

        let problem = StaticProblem::new(&body, &load)?;
        let mut mask = vec![false; load.len()];
        for &node in &self.clamped {
            mask[3 * node..3 * node + 3].fill(true);
        }
        let mut x: Vec<f64> = self.nodes.iter().flatten().copied().collect();
        let mut workspace = vec![0.0; Newton::<f64>::workspace_len(&problem)];
        let mut newton = Newton::new(NewtonConfig::new(1e-9))?;

        let progress = newton.advance(
            &problem,
            DofMask::new(&mask),
            &mut x,
            &mut workspace,
            &mut Budget::WorkUnits(u64::MAX),
        )?;

        if progress.stop != StopReason::Converged {
            return Err(Error::LineSearchFailed);
        }

        Ok(self.nodes[self.tip()][1] - x[3 * self.tip() + 1])
    }

    /// The projective dynamics constraints: one strain per tetrahedron with stiffness
    /// `2 mu = young`, and a stiff pin per clamped node.
    ///
    /// # Errors
    ///
    /// [`Error::DegenerateElement`] for a flat tetrahedron, which the block rules out.
    pub fn constraints(&self) -> Result<Model, Error> {
        let strains = self
            .cells
            .iter()
            .map(|cell| Strain::at_rest(&self.nodes, cell.map(|n| n as usize), self.young))
            .collect::<Result<Vec<_>, _>>()?;
        let pins = self
            .clamped
            .iter()
            .map(|&node| Pin {
                node,
                target: self.nodes[node],
                weight: 1e9,
            })
            .collect();

        Ok(Model { strains, pins })
    }

    /// Releases the beam from rest and runs `frames` frames of projective dynamics with
    /// `iterations` local-global iterations, damping `damping` per second, and a work
    /// budget per frame if given.
    ///
    /// # Errors
    ///
    /// Any error of [`Pd::new`] or [`Pd::step`].
    pub fn settle(
        &self,
        iterations: u32,
        frames: u32,
        damping: f64,
        frame_budget: Option<u64>,
    ) -> Result<Settling, Error> {
        let Model { strains, pins } = self.constraints()?;
        let constraints = Constraints {
            springs: &[],
            strains: &strains,
            pins: &pins,
        };
        let solver = Pd::new(PdConfig {
            iterations,
            damping,
            gravity: [0.0, -GRAVITY, 0.0],
            ..PdConfig::new()
        })?;
        let n = self.nodes.len();
        let mut positions = self.nodes.clone();
        let mut velocities = vec![[0.0; 3]; n];
        let mut vectors = vec![[0.0; 3]; Workspace::<f64>::vectors_len(n)];
        let mut scalars = vec![0.0; Workspace::<f64>::scalars_len(n)];
        let mut workspace = Workspace::new(&mut vectors, &mut scalars, n)?;
        let mut nodes = Nodes::new(&mut positions, &mut velocities, &self.masses)?;
        let mut summary = Settling {
            deflection: 0.0,
            early: 0.0,
            top_speed: 0.0,
            frames,
            min_iterations: u32::MAX,
            max_work: 0,
        };

        for frame in 1..=frames {
            let mut budget = Budget::WorkUnits(frame_budget.unwrap_or(u64::MAX));
            let report =
                solver.step(&mut nodes, constraints, &mut workspace, FRAME, &mut budget)?;

            summary.min_iterations = summary.min_iterations.min(report.iterations);
            summary.max_work = summary.max_work.max(report.spent.work_units);

            if frame == EARLY_FRAME {
                summary.early = self.nodes[self.tip()][1] - nodes.positions()[self.tip()][1];
            }
        }

        summary.deflection = self.nodes[self.tip()][1] - nodes.positions()[self.tip()][1];
        summary.top_speed = nodes
            .velocities()
            .iter()
            .map(|v| femto_core::Scalar::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
            .fold(0.0, f64::max);

        Ok(summary)
    }
}

/// Swaps two vertices of `cell` if it is negatively oriented at `nodes`, which is when
/// `Strain::at_rest` rejects it.
fn oriented(nodes: &[Vec3<f64>], cell: [u32; 4]) -> [u32; 4] {
    let indices = cell.map(|n| n as usize);

    if Strain::at_rest(nodes, indices, 1.0).is_ok() {
        cell
    } else {
        [cell[0], cell[2], cell[1], cell[3]]
    }
}
