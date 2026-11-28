//! Tests of projective dynamics against finite differences, energy monotonicity, statics
//! and the budget contract.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::solve::Diagonal;
use tempering_core::Budget;
use tempering_core::gradient::{Differentiable, check};

use super::{Pd, PdConfig};
use crate::pd::system::SystemMatrix;
use crate::pd::{Constraints, IncrementalPotential, Nodes, Pin, Spring, Strain, Vec3, Workspace};

/// Frame length, in seconds.
const DT: f64 = 1.0 / 60.0;

/// A block of `n x 1 x 1` unit cubes of side `size`, six tetrahedra each, as positions and
/// tetrahedra.
fn block(cubes: usize, size: f64, height: f64) -> (Vec<Vec3<f64>>, Vec<[usize; 4]>) {
    let node = |x: usize, y: usize, z: usize| x * 4 + y * 2 + z;
    let positions = (0..(cubes + 1) * 4)
        .map(|k| {
            let f = |i: usize| f64::from(u32::try_from(i).unwrap());

            [
                size * f(k / 4),
                height + size * f(k / 2 % 2),
                size * f(k % 2),
            ]
        })
        .collect::<Vec<_>>();
    let kuhn = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let mut tets = Vec::new();

    for cube in 0..cubes {
        let corner = |c: usize| node(cube + (c & 1), c >> 1 & 1, c >> 2 & 1);

        for tet in kuhn {
            let mut t = tet.map(corner);
            let probe = Strain::at_rest(&positions, t, 1.0);

            if probe.is_err() {
                t.swap(1, 2);
            }

            tets.push(t);
        }
    }

    (positions, tets)
}

/// Strain constraints of stiffness `stiffness` for the tetrahedra at rest.
fn strains(positions: &[Vec3<f64>], tets: &[[usize; 4]], stiffness: f64) -> Vec<Strain<f64>> {
    tets.iter()
        .map(|&t| Strain::at_rest(positions, t, stiffness).unwrap())
        .collect()
}

/// The incremental potential as a function of the flattened positions.
struct Flat<'a>(IncrementalPotential<'a, f64>);

impl Flat<'_> {
    /// Unflattens a vector of positions.
    fn unflatten(x: &[f64]) -> Vec<Vec3<f64>> {
        x.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
    }
}

impl Differentiable<f64> for Flat<'_> {
    fn dim(&self) -> usize {
        3 * self.0.masses.len()
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        self.0.value(&Self::unflatten(x))
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], _scratch: &mut [f64]) -> f64 {
        let positions = Self::unflatten(x);
        let mut out = vec![[0.0; 3]; positions.len()];
        self.0.gradient(&positions, &mut out);

        for (chunk, g) in gradient.chunks_exact_mut(3).zip(&out) {
            chunk.copy_from_slice(g);
        }

        self.0.value(&positions)
    }
}

/// Owned node state and workspace buffers.
struct Scene {
    /// Positions.
    positions: Vec<Vec3<f64>>,
    /// Velocities.
    velocities: Vec<Vec3<f64>>,
    /// Masses.
    masses: Vec<f64>,
    /// Vector workspace.
    vectors: Vec<Vec3<f64>>,
    /// Scalar workspace.
    scalars: Vec<f64>,
}

impl Scene {
    /// Nodes at rest at `positions` with mass `mass` each.
    fn new(positions: Vec<Vec3<f64>>, mass: f64) -> Self {
        let n = positions.len();

        Self {
            positions,
            velocities: vec![[0.0; 3]; n],
            masses: vec![mass; n],
            vectors: vec![[0.0; 3]; Workspace::<f64>::vectors_len(n)],
            scalars: vec![0.0; Workspace::<f64>::scalars_len(n)],
        }
    }

    /// One step with `budget`.
    fn step(
        &mut self,
        solver: &Pd<f64>,
        constraints: Constraints<'_, f64>,
        budget: &mut Budget,
    ) -> super::StepReport {
        let n = self.positions.len();
        let mut workspace = Workspace::new(&mut self.vectors, &mut self.scalars, n).unwrap();
        let mut nodes =
            Nodes::new(&mut self.positions, &mut self.velocities, &self.masses).unwrap();

        solver
            .step(&mut nodes, constraints, &mut workspace, DT, budget)
            .unwrap()
    }

    /// `frames` steps with an unlimited budget.
    fn run(&mut self, solver: &Pd<f64>, constraints: Constraints<'_, f64>, frames: usize) {
        for _ in 0..frames {
            self.step(solver, constraints, &mut Budget::Steps(u32::MAX));
        }
    }
}

/// A sheared, stretched copy of `positions`.
fn deformed(positions: &[Vec3<f64>]) -> Vec<Vec3<f64>> {
    positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let wobble = 0.03 * f64::from(u32::try_from(i % 5).unwrap());
            [
                1.2 * p[0] + 0.3 * p[1],
                0.9 * p[1] + wobble,
                p[2] - 0.1 * p[0],
            ]
        })
        .collect()
}

/// The gradient of the incremental potential with springs, strains and pins matches
/// finite differences.
#[test]
fn potential_gradient_matches_finite_differences() {
    let (positions, tets) = block(2, 1.0, 0.0);
    let strain = strains(&positions, &tets, 30.0);
    let springs = [Spring::at_rest(&positions, 0, 11, 50.0)];
    let pins = [Pin {
        node: 3,
        target: [0.2, 1.4, -0.3],
        weight: 80.0,
    }];
    let inertial = deformed(&deformed(&positions));
    let masses = vec![0.7; positions.len()];
    let potential = IncrementalPotential {
        masses: &masses,
        inertial: &inertial,
        dt: 0.1,
        constraints: Constraints {
            springs: &springs,
            strains: &strain,
            pins: &pins,
        },
    };
    let x: Vec<f64> = deformed(&positions).into_iter().flatten().collect();
    let function = Flat(potential);
    let mut workspace = vec![0.0; check::gradient_workspace_len(&function)];

    let report = check::gradient(&function, &x, check::default_step(), &mut workspace).unwrap();

    assert!(report.is_within(1e-7), "{report:?}");
}

/// The global matrix is symmetric and its diagonal matches its action on unit vectors.
#[test]
fn system_matrix_is_symmetric_with_the_right_diagonal() {
    use crate::operator::LinearOperator;

    let (positions, tets) = block(1, 1.0, 0.0);
    let strain = strains(&positions, &tets, 10.0);
    let springs = [Spring::at_rest(&positions, 0, 7, 5.0)];
    let pins = [Pin {
        node: 2,
        target: [0.0; 3],
        weight: 3.0,
    }];
    let masses = vec![1.5; positions.len()];
    let system = SystemMatrix {
        masses: &masses,
        inverse_h_squared: 4.0,
        constraints: Constraints {
            springs: &springs,
            strains: &strain,
            pins: &pins,
        },
    };
    let n = positions.len();
    let column = |j: usize| {
        let mut unit = vec![0.0; n];
        unit[j] = 1.0;
        let mut out = vec![0.0; n];
        system.apply(&unit, &mut out, &mut []).unwrap();
        out
    };
    let columns: Vec<Vec<f64>> = (0..n).map(column).collect();
    let mut diagonal = vec![0.0; n];
    system.diagonal(&mut diagonal).unwrap();

    for i in 0..n {
        assert!((columns[i][i] - diagonal[i]).abs() < 1e-12);

        for j in 0..n {
            assert!((columns[i][j] - columns[j][i]).abs() < 1e-12);
        }
    }
}

/// More local-global iterations never give a higher incremental potential.
#[test]
fn iterations_never_raise_the_energy() {
    let (positions, tets) = block(3, 0.5, 1.0);
    let strain = strains(&positions, &tets, 2000.0);
    let pins = [
        Pin {
            node: 0,
            target: positions[0],
            weight: 1e5,
        },
        Pin {
            node: 1,
            target: positions[1],
            weight: 1e5,
        },
    ];
    let constraints = Constraints {
        springs: &[],
        strains: &strain,
        pins: &pins,
    };
    let mut previous = f64::INFINITY;

    for iterations in [1, 2, 4, 8, 16, 32] {
        let solver = Pd::new(PdConfig {
            iterations,
            max_linear_iterations: 200,
            force_tolerance: 1e-12,
            ..PdConfig::new()
        })
        .unwrap();
        let mut scene = Scene::new(positions.clone(), 0.1);
        scene
            .velocities
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| v[1] = -0.5 * f64::from(u32::try_from(i).unwrap()));
        let inertial: Vec<Vec3<f64>> = scene
            .positions
            .iter()
            .zip(&scene.velocities)
            .map(|(x, v)| {
                [
                    x[0] + DT * v[0],
                    x[1] + DT * v[1] - DT * DT * 9.81,
                    x[2] + DT * v[2],
                ]
            })
            .collect();

        scene.step(&solver, constraints, &mut Budget::Steps(u32::MAX));

        let energy = IncrementalPotential {
            masses: &scene.masses,
            inertial: &inertial,
            dt: DT,
            constraints,
        }
        .value(&scene.positions);

        assert!(
            energy <= previous * (1.0 + 1e-12),
            "{iterations}: {energy} > {previous}"
        );
        previous = energy;
    }
}

/// A rest shape without gravity or velocity stays exactly where it is.
#[test]
fn rest_is_an_equilibrium() {
    let (positions, tets) = block(2, 1.0, 0.0);
    let strain = strains(&positions, &tets, 100.0);
    let constraints = Constraints {
        springs: &[],
        strains: &strain,
        pins: &[],
    };
    let solver = Pd::new(PdConfig {
        gravity: [0.0; 3],
        ..PdConfig::new()
    })
    .unwrap();
    let mut scene = Scene::new(positions.clone(), 1.0);

    scene.run(&solver, constraints, 10);

    for (a, b) in scene.positions.iter().zip(&positions) {
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12));
    }
}

/// A block falling freely translates rigidly: uniform gravity strains nothing.
#[test]
fn free_fall_is_rigid() {
    let (positions, tets) = block(2, 1.0, 5.0);
    let strain = strains(&positions, &tets, 100.0);
    let constraints = Constraints {
        springs: &[],
        strains: &strain,
        pins: &[],
    };
    let solver = Pd::new(PdConfig::new()).unwrap();
    let mut scene = Scene::new(positions, 1.0);

    scene.run(&solver, constraints, 30);

    assert!(constraints.energy(&scene.positions) < 1e-12);
    assert!(scene.positions[0][1] < 5.0 - 0.5 * 9.81 * 0.25);
}

/// A soft block on the ground comes to rest on it, pressed but not crushed.
#[test]
fn block_rests_on_the_ground() {
    let (positions, tets) = block(3, 0.2, 0.3);
    let strain = strains(&positions, &tets, 5e4);
    let constraints = Constraints {
        springs: &[],
        strains: &strain,
        pins: &[],
    };
    let solver = Pd::new(PdConfig {
        damping: 2.0,
        ground: Some(0.0),
        friction: 0.5,
        ..PdConfig::new()
    })
    .unwrap();
    let mut scene = Scene::new(positions, 0.5);

    scene.run(&solver, constraints, 300);

    let lowest = scene
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let highest = scene
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let speed = scene
        .velocities
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0, f64::max);

    assert!((0.0..1e-3).contains(&lowest), "{lowest}");
    assert!(highest > 0.15 && highest < 0.2 + 1e-6, "{highest}");
    assert!(speed < 0.05, "{speed}");
}

/// A spring of 100 N/m under a 2 kg mass deflects by `m g / k` at rest.
#[test]
fn spring_deflection_is_static() {
    let springs = [Spring {
        nodes: [0, 1],
        rest: 1.0,
        weight: 100.0,
    }];
    let pins = [Pin {
        node: 0,
        target: [0.0; 3],
        weight: 1e9,
    }];
    let constraints = Constraints {
        springs: &springs,
        strains: &[],
        pins: &pins,
    };
    let solver = Pd::new(PdConfig {
        damping: 5.0,
        ..PdConfig::new()
    })
    .unwrap();
    let mut scene = Scene::new(vec![[0.0; 3], [0.0, -1.0, 0.0]], 2.0);

    scene.run(&solver, constraints, 900);

    let deflection = -scene.positions[1][1] - 1.0;
    let expected = 2.0 * 9.81 / 100.0;

    assert!(
        (deflection - expected).abs() < 1e-4 * expected,
        "{deflection} vs {expected}"
    );
}

/// Budgets cap the iterations; one that cannot cover a single one changes nothing.
#[test]
fn budget_caps_iterations() {
    let (positions, tets) = block(2, 1.0, 1.0);
    let strain = strains(&positions, &tets, 100.0);
    let constraints = Constraints {
        springs: &[],
        strains: &strain,
        pins: &[],
    };
    let solver = Pd::new(PdConfig::new()).unwrap();
    let per_iteration = solver.iteration_cost().work_units;
    let mut scene = Scene::new(positions, 1.0);

    let mut tight = Budget::WorkUnits(1 + 3 * per_iteration);
    let report = scene.step(&solver, constraints, &mut tight);
    assert!(
        report.iterations >= 3 && report.iterations <= 10,
        "{report:?}"
    );
    assert!(report.spent.work_units <= 1 + 3 * per_iteration);

    let before = scene.positions.clone();
    let report = scene.step(&solver, constraints, &mut Budget::WorkUnits(per_iteration));
    assert!(!report.advanced());
    assert_eq!(scene.positions, before);
}

/// Same inputs, same trajectory, bit for bit.
#[test]
fn deterministic() {
    let run = || {
        let (positions, tets) = block(2, 0.5, 0.5);
        let strain = strains(&positions, &tets, 1e3);
        let constraints = Constraints {
            springs: &[],
            strains: &strain,
            pins: &[],
        };
        let solver = Pd::new(PdConfig {
            ground: Some(0.0),
            friction: 0.3,
            ..PdConfig::new()
        })
        .unwrap();
        let mut scene = Scene::new(positions, 1.0);
        scene.run(&solver, constraints, 60);
        scene.positions
    };

    assert_eq!(run(), run());
}

/// Invalid configurations, time steps, workspaces and indices are reported.
#[test]
fn invalid_input_is_reported() {
    assert!(
        Pd::new(PdConfig {
            iterations: 0,
            ..PdConfig::<f64>::new()
        })
        .is_err()
    );
    assert!(
        Pd::new(PdConfig {
            friction: -1.0,
            ..PdConfig::<f64>::new()
        })
        .is_err()
    );

    let solver = Pd::new(PdConfig::new()).unwrap();
    let mut positions = vec![[0.0; 3]; 2];
    let mut velocities = vec![[0.0; 3]; 2];
    let masses = vec![1.0; 2];
    let mut vectors = vec![[0.0; 3]; 6];
    let mut scalars = vec![0.0; 14];
    let far = [Spring {
        nodes: [0, 5],
        rest: 1.0,
        weight: 1.0,
    }];
    let mut budget = Budget::Steps(1000);

    assert!(Nodes::new(&mut positions, &mut velocities, &[1.0, 0.0]).is_err());
    assert!(Workspace::new(&mut vectors, &mut scalars[..13], 2).is_err());

    let mut workspace = Workspace::new(&mut vectors, &mut scalars, 2).unwrap();
    let mut nodes = Nodes::new(&mut positions, &mut velocities, &masses).unwrap();
    let broken = Constraints {
        springs: &far,
        strains: &[],
        pins: &[],
    };
    let fine = Constraints {
        springs: &[],
        strains: &[],
        pins: &[],
    };

    assert_eq!(
        solver.step(&mut nodes, broken, &mut workspace, DT, &mut budget),
        Err(crate::Error::InvalidStructure)
    );
    assert!(
        solver
            .step(&mut nodes, fine, &mut workspace, -1.0, &mut budget)
            .is_err()
    );
    assert_eq!(budget, Budget::Steps(1000));
}
