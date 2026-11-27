//! A cantilever beam in plane stress under an end shear load.
//!
//! The beam occupies `[0, length] x [0, height]`, is clamped at `x = 0` and carries a
//! downward shear force, spread uniformly over the end face `x = length`.
//!
//! ```text
//!  clamped  |==================================|  | P
//!  x = 0    |==================================|  v
//!           <------------- length ------------->
//! ```
//!
//! # What the reference is, and what it is not
//!
//! The tip deflection is compared with beam theory:
//!
//! - Euler-Bernoulli: `P L^3 / (3 E I)` with `I = H^3 / 12` per unit thickness.
//! - Timoshenko: the same plus the shear deflection `P L / (kappa G H)` with `kappa = 5/6`.
//!
//! Beam theory is not the exact solution of the two-dimensional problem. It assumes plane
//! cross-sections and ignores the fully clamped support, which restrains the Poisson
//! contraction at the wall. For a slender beam the two-dimensional solution approaches the
//! Timoshenko value to within about a percent; the tests check exactly that, and no more.
//!
//! Linear triangles are stiff in bending. The deflection converges from below, at second
//! order in the mesh size, but needs several elements through the height before the error
//! drops to a few percent.

use alloc::vec;
use alloc::vec::Vec;

use temper_fem_core::Error;
use temper_fem_core::material::LinearIsotropic;
use temper_fem_solve::matrix_free::Elasticity;

use crate::Path;
use crate::grid::{Mesh, rectangle, right_edges};
use crate::patch::traction_load;
use crate::solve::{Assembled, Solution, solve_dirichlet};

/// Relative residual at which the linear solves stop.
pub const SOLVER_TOLERANCE: f64 = 1e-10;

/// Geometry, material and loading of the beam. Lengths, forces and moduli are in any
/// consistent system of units; the thickness is one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    /// Length from the clamped end to the loaded end.
    pub length: f64,
    /// Height of the cross-section.
    pub height: f64,
    /// Young's modulus.
    pub young: f64,
    /// Poisson's ratio.
    pub poisson: f64,
    /// Total shear force on the end face, positive downward.
    pub load: f64,
}

impl Beam {
    /// A slender steel-like beam: 8 long, 1 high, `E = 1000`, `nu = 0.3`, unit load.
    pub const SLENDER: Self = Self {
        length: 8.0,
        height: 1.0,
        young: 1000.0,
        poisson: 0.3,
        load: 1.0,
    };

    /// The downward tip deflection of Euler-Bernoulli beam theory.
    #[must_use]
    pub fn euler_bernoulli(&self) -> f64 {
        let inertia = self.height * self.height * self.height / 12.0;

        self.load * self.length * self.length * self.length / (3.0 * self.young * inertia)
    }

    /// The downward tip deflection of Timoshenko beam theory with the shear correction
    /// factor 5/6.
    #[must_use]
    pub fn timoshenko(&self) -> f64 {
        let shear_modulus = self.young / (2.0 * (1.0 + self.poisson));

        self.euler_bernoulli() + self.load * self.length / (5.0 / 6.0 * shear_modulus * self.height)
    }
}

/// One row of the refinement table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    /// Grid squares through the height.
    pub ny: usize,
    /// Grid squares along the length.
    pub nx: usize,
    /// Degrees of freedom, constrained ones included.
    pub dofs: usize,
    /// Downward deflection of the mid-height node of the end face.
    pub tip_deflection: f64,
    /// The deflection divided by the Timoshenko reference.
    pub ratio: f64,
    /// Conjugate gradient iterations.
    pub iterations: u32,
}

/// Solves the beam with `ny` grid squares through the height and square grid cells.
///
/// Returns the mesh and the displacement field, two degrees of freedom per node.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve, and
/// [`temper_core::Error::InvalidParameter`] if `ny` is zero or odd (the tip deflection is
/// read at the mid-height node).
pub fn solve(beam: &Beam, ny: usize, path: Path) -> Result<(Mesh<2, 3>, Solution), Error> {
    if ny == 0 || ny % 2 != 0 {
        return Err(Error::Core(temper_core::Error::InvalidParameter));
    }

    let nx = cells_along(beam, ny);
    let mesh = rectangle(nx, ny, beam.length, beam.height);
    let view = mesh.view();
    let material = LinearIsotropic::plane_stress(beam.young, beam.poisson)?;
    let constrained: Vec<bool> = mesh
        .nodes
        .iter()
        .flat_map(|[x, _]| [x.abs() < 1e-12; 2])
        .collect();
    let prescribed = vec![0.0; constrained.len()];
    let traction = [0.0, -beam.load / beam.height];
    let load = traction_load(&mesh, &right_edges(nx, ny), traction)?;

    let solution = match path {
        Path::Assembled => {
            let matrix = Assembled::elasticity(&view, &material)?;

            solve_dirichlet(
                matrix.view(),
                &constrained,
                &prescribed,
                load,
                SOLVER_TOLERANCE,
            )?
        }
        Path::MatrixFree => solve_dirichlet(
            Elasticity::new(view, material),
            &constrained,
            &prescribed,
            load,
            SOLVER_TOLERANCE,
        )?,
    };

    Ok((mesh, solution))
}

/// Returns the number of grid squares along the beam that keeps the cells square.
fn cells_along(beam: &Beam, ny: usize) -> usize {
    let exact = beam.length / beam.height * crate::grid::count(ny);
    let mut cells = 1;

    while crate::grid::count(cells) + 0.5 < exact {
        cells += 1;
    }

    cells
}

/// Solves the beam and summarizes the result as a table row.
///
/// # Errors
///
/// The same as [`solve`].
pub fn row(beam: &Beam, ny: usize, path: Path) -> Result<Row, Error> {
    let (mesh, solution) = solve(beam, ny, path)?;
    let nx = cells_along(beam, ny);
    let tip_node = (ny / 2) * (nx + 1) + nx;
    let tip_deflection = -solution.values[tip_node * 2 + 1];

    Ok(Row {
        ny,
        nx,
        dofs: mesh.nodes.len() * 2,
        tip_deflection,
        ratio: tip_deflection / beam.timoshenko(),
        iterations: solution.stats.iterations,
    })
}
