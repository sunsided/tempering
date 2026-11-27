//! Steady heat conduction with a manufactured solution.
//!
//! On the unit square the function `u(x, y) = sin(pi x) sin(pi y)` vanishes on the boundary
//! and satisfies `-laplace(u) = f` with `f = 2 pi^2 u`. Solving that problem with linear
//! triangles on a sequence of refined meshes must give errors that shrink at the textbook
//! rates:
//!
//! | Norm | Expected rate | Meaning |
//! |---|---|---|
//! | L2 norm of `u - u_h` | `h^2` | halving `h` quarters the error |
//! | L2 norm of `grad(u - u_h)` | `h^1` | halving `h` halves the error |

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use temper_fem_core::Error;
use temper_fem_core::element::{AffineCell, LinearSimplex, shape_functions};
use temper_fem_core::kernel::load;
use temper_fem_core::quadrature::triangle;
use temper_fem_solve::matrix_free::Diffusion;

use crate::Path;
use crate::grid::{Mesh, count, rectangle};
use crate::solve::{Assembled, Solution, solve_dirichlet};

/// Relative residual at which the linear solves stop. Far below the discretization error
/// of every mesh in the study.
pub const SOLVER_TOLERANCE: f64 = 1e-12;

/// The manufactured solution `sin(pi x) sin(pi y)`.
#[must_use]
pub fn exact(point: [f64; 2]) -> f64 {
    libm::sin(PI * point[0]) * libm::sin(PI * point[1])
}

/// The gradient of the manufactured solution.
#[must_use]
pub fn exact_gradient(point: [f64; 2]) -> [f64; 2] {
    [
        PI * libm::cos(PI * point[0]) * libm::sin(PI * point[1]),
        PI * libm::sin(PI * point[0]) * libm::cos(PI * point[1]),
    ]
}

/// The heat source `2 pi^2 sin(pi x) sin(pi y)` that produces the manufactured solution.
#[must_use]
pub fn source(point: [f64; 2]) -> f64 {
    2.0 * PI * PI * exact(point)
}

/// One row of the refinement table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    /// Number of grid intervals per side.
    pub intervals: usize,
    /// Mesh size: the side length of a grid square.
    pub h: f64,
    /// Number of nodes, constrained ones included.
    pub nodes: usize,
    /// L2 norm of the error in the solution.
    pub l2_error: f64,
    /// L2 norm of the error in the gradient.
    pub gradient_error: f64,
    /// Conjugate gradient iterations.
    pub iterations: u32,
    /// Final residual relative to the right-hand side.
    pub relative_residual: f64,
}

/// Solves the manufactured problem on a grid with `intervals` squares per side.
///
/// Returns the mesh together with the discrete solution.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve.
pub fn solve(intervals: usize, path: Path) -> Result<(Mesh<2, 3>, Solution), Error> {
    let mesh = rectangle(intervals, intervals, 1.0, 1.0);
    let view = mesh.view();
    let boundary =
        mesh.node_flags(|[x, y]| on_unit_interval_boundary(*x) || on_unit_interval_boundary(*y));
    let prescribed = vec![0.0; mesh.nodes.len()];
    let load = source_load(&mesh)?;

    let solution = match path {
        Path::Assembled => {
            let matrix = Assembled::diffusion(&view)?;

            solve_dirichlet(
                matrix.view(),
                &boundary,
                &prescribed,
                load,
                SOLVER_TOLERANCE,
            )?
        }
        Path::MatrixFree => solve_dirichlet(
            Diffusion::new(view, 1.0),
            &boundary,
            &prescribed,
            load,
            SOLVER_TOLERANCE,
        )?,
    };

    Ok((mesh, solution))
}

/// Returns `true` if a coordinate lies on an end of the unit interval, up to rounding.
fn on_unit_interval_boundary(coordinate: f64) -> bool {
    coordinate.abs() < 1e-12 || (coordinate - 1.0).abs() < 1e-12
}

/// Integrates the heat source against the shape functions of every cell.
fn source_load(mesh: &Mesh<2, 3>) -> Result<Vec<f64>, Error> {
    let view = mesh.view();
    let rule = triangle::degree4::<f64>();
    let mut global = vec![0.0; mesh.nodes.len()];
    let mut local = [0.0; 3];

    for cell in 0..view.cell_count() {
        load::scalar(&view.cell(cell)?, &rule, source, &mut local);
        view.scatter_add(cell, &local.map(|value| [value]), &mut global)?;
    }

    Ok(global)
}

/// Returns the L2 norms of the error in the solution and in its gradient.
///
/// # Errors
///
/// Returns [`Error::DegenerateElement`] if the mesh contains a degenerate cell, and
/// [`Error::DimensionMismatch`] if `values` does not hold one entry per node.
pub fn errors(mesh: &Mesh<2, 3>, values: &[f64]) -> Result<(f64, f64), Error> {
    let view = mesh.view();
    let rule = triangle::degree4::<f64>();
    let mut solution_error = 0.0;
    let mut gradient_error = 0.0;

    for index in 0..view.cell_count() {
        let cell = view.cell(index)?;
        let nodal = view.gather::<1>(index, values)?.map(|[value]| value);
        let gradient = cell.scalar_gradient(&nodal);

        for point in rule {
            let position = cell.map(point.position);
            let shape = shape_functions::<f64, 2, 3>(point.position);
            let interpolated: f64 = shape
                .iter()
                .zip(nodal)
                .map(|(weight, value)| weight * value)
                .sum();
            let reference = exact_gradient(position);
            let weight = cell.measure() * point.weight;

            let value_error = interpolated - exact(position);
            let slope_error = [gradient[0] - reference[0], gradient[1] - reference[1]];

            solution_error += weight * value_error * value_error;
            gradient_error +=
                weight * (slope_error[0] * slope_error[0] + slope_error[1] * slope_error[1]);
        }
    }

    Ok((libm::sqrt(solution_error), libm::sqrt(gradient_error)))
}

/// Solves the problem on every grid in `levels` and returns the refinement table.
///
/// # Errors
///
/// Returns the first error of any solve.
pub fn study(levels: &[usize], path: Path) -> Result<Vec<Row>, Error> {
    levels
        .iter()
        .map(|&intervals| {
            let (mesh, solution) = solve(intervals, path)?;
            let (l2_error, gradient_error) = errors(&mesh, &solution.values)?;

            Ok(Row {
                intervals,
                h: 1.0 / count(intervals),
                nodes: mesh.nodes.len(),
                l2_error,
                gradient_error,
                iterations: solution.stats.iterations,
                relative_residual: solution.stats.relative_residual(),
            })
        })
        .collect()
}

/// Returns the observed order of convergence between two rows: the exponent `p` in
/// `error ~ h^p`.
#[must_use]
pub fn observed_rate(coarse: (f64, f64), fine: (f64, f64)) -> f64 {
    let ((coarse_h, coarse_error), (fine_h, fine_error)) = (coarse, fine);

    libm::log(coarse_error / fine_error) / libm::log(coarse_h / fine_h)
}
