//! Steady heat conduction with a manufactured solution.
//!
//! On the unit box in `D` dimensions the function `u(x) = prod(sin(pi x_i))` vanishes on
//! the boundary and satisfies `-laplace(u) = f` with `f = D pi^2 u`. Solving that problem on
//! a sequence of refined meshes must give errors that shrink at the textbook rates, which
//! depend on the polynomial degree `p` of the element:
//!
//! | Norm | Expected rate | Elements |
//! |---|---|---|
//! | L2 norm of `u - u_h` | `h^(p + 1)` | `h^2` for linear, `h^3` for quadratic |
//! | L2 norm of `grad(u - u_h)` | `h^p` | `h^1` for linear, `h^2` for quadratic |
//!
//! [`study`] runs the original study on linear triangles; [`study_on`] runs it on any
//! family of meshes, for every element of the crates.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use femto_core::Error;
use femto_core::element::{Element, ElementNodes, Integrable};
use femto_core::kernel::integrated::load;
use femto_core::quadrature::{QuadraturePoint, cube, line, square, tetrahedron, triangle};
use femto_solve::matrix_free::Diffusion;

use crate::Path;
use crate::grid::{Mesh, count, rectangle};
use crate::solve::{Assembled, Solution, solve_dirichlet};

/// Relative residual at which the linear solves stop. Far below the discretization error
/// of every mesh in the study.
pub const SOLVER_TOLERANCE: f64 = 1e-12;

/// The manufactured solution `prod(sin(pi x_i))`.
#[must_use]
pub fn exact<const D: usize>(point: [f64; D]) -> f64 {
    point.iter().map(|&x| libm::sin(PI * x)).product()
}

/// The gradient of the manufactured solution.
#[must_use]
pub fn exact_gradient<const D: usize>(point: [f64; D]) -> [f64; D] {
    core::array::from_fn(|axis| {
        point
            .iter()
            .enumerate()
            .map(|(other, &x)| {
                if other == axis {
                    PI * libm::cos(PI * x)
                } else {
                    libm::sin(PI * x)
                }
            })
            .product()
    })
}

/// The heat source `D pi^2 prod(sin(pi x_i))` that produces the manufactured solution.
#[must_use]
pub fn source<const D: usize>(point: [f64; D]) -> f64 {
    count(D) * PI * PI * exact(point)
}

/// A quadrature rule accurate enough to measure the errors of an element: degree 4 or more
/// on simplices, 3 points per axis on tensor-product cells.
///
/// The stiffness rules of the elements are not suitable: bilinear and trilinear gradients
/// are superconvergent at the 2-point Gauss points, which would hide the true rate.
pub trait ErrorRule<const D: usize> {
    /// Returns the rule.
    fn error_rule() -> Vec<QuadraturePoint<f64, D>>;
}

/// Implements [`ErrorRule`] for the node array of one element type.
macro_rules! error_rule {
    ($d:literal, $n:literal, $rule:expr) => {
        impl ErrorRule<$d> for [[f64; $d]; $n] {
            fn error_rule() -> Vec<QuadraturePoint<f64, $d>> {
                $rule.to_vec()
            }
        }
    };
}

error_rule!(1, 2, line::degree5::<f64>());
error_rule!(1, 3, line::degree5::<f64>());
error_rule!(2, 3, triangle::degree4::<f64>());
error_rule!(2, 6, triangle::degree4::<f64>());
error_rule!(2, 4, square::gauss3::<f64>());
error_rule!(2, 8, square::gauss3::<f64>());
error_rule!(3, 4, tetrahedron::degree5::<f64>());
error_rule!(3, 10, tetrahedron::degree5::<f64>());
error_rule!(3, 8, cube::gauss3::<f64>());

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

/// Solves the manufactured problem on a grid of linear triangles with `intervals` squares
/// per side.
///
/// Returns the mesh together with the discrete solution.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve.
pub fn solve(intervals: usize, path: Path) -> Result<(Mesh<2, 3>, Solution), Error> {
    let mesh = rectangle(intervals, intervals, 1.0, 1.0);
    let solution = solve_on(&mesh, path)?;

    Ok((mesh, solution))
}

/// Solves the manufactured problem on any mesh of the unit box.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve.
pub fn solve_on<const D: usize, const N: usize>(
    mesh: &Mesh<D, N>,
    path: Path,
) -> Result<Solution, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N> + ErrorRule<D>,
{
    let view = mesh.view();
    let boundary = mesh.node_flags(|node| node.iter().any(|&c| on_unit_interval_boundary(c)));
    let prescribed = vec![0.0; mesh.nodes.len()];
    let load = source_load(mesh)?;

    match path {
        Path::Assembled => {
            let matrix = Assembled::diffusion(&view)?;
            solve_dirichlet(
                matrix.view(),
                &boundary,
                &prescribed,
                load,
                SOLVER_TOLERANCE,
            )
        }
        Path::MatrixFree => solve_dirichlet(
            Diffusion::new(view, 1.0),
            &boundary,
            &prescribed,
            load,
            SOLVER_TOLERANCE,
        ),
    }
}

/// Returns `true` if a coordinate lies on an end of the unit interval, up to rounding.
fn on_unit_interval_boundary(coordinate: f64) -> bool {
    coordinate.abs() < 1e-12 || (coordinate - 1.0).abs() < 1e-12
}

/// Integrates the heat source against the shape functions of every cell.
fn source_load<const D: usize, const N: usize>(mesh: &Mesh<D, N>) -> Result<Vec<f64>, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N> + ErrorRule<D>,
{
    let view = mesh.view();
    let rule = <[[f64; D]; N] as ErrorRule<D>>::error_rule();
    let mut global = vec![0.0; mesh.nodes.len()];
    let mut local = [0.0; N];

    for cell in 0..view.cell_count() {
        load::scalar(&view.element(cell)?, &rule, source, &mut local)?;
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
pub fn errors<const D: usize, const N: usize>(
    mesh: &Mesh<D, N>,
    values: &[f64],
) -> Result<(f64, f64), Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N> + ErrorRule<D>,
{
    let view = mesh.view();
    let rule = <[[f64; D]; N] as ErrorRule<D>>::error_rule();
    let mut solution_error = 0.0;
    let mut gradient_error = 0.0;

    for index in 0..view.cell_count() {
        let element = view.element(index)?;
        let nodal = view.gather::<1>(index, values)?.map(|[value]| value);

        for point in &rule {
            let evaluation = element.evaluate(point.position)?;
            let position = element.position(point.position);
            let weight = point.weight * evaluation.density;
            let value_error = evaluation.interpolate(&nodal) - exact(position);
            let slope = evaluation.scalar_gradient(&nodal);
            let reference = exact_gradient(position);
            let slope_error: f64 = slope
                .iter()
                .zip(reference)
                .map(|(computed, expected)| (computed - expected) * (computed - expected))
                .sum();

            solution_error += weight * value_error * value_error;
            gradient_error += weight * slope_error;
        }
    }

    Ok((libm::sqrt(solution_error), libm::sqrt(gradient_error)))
}

/// Solves the linear triangle problem on every grid in `levels` and returns the
/// refinement table.
///
/// # Errors
///
/// Returns the first error of any solve.
pub fn study(levels: &[usize], path: Path) -> Result<Vec<Row>, Error> {
    study_on(levels, path, |intervals| {
        rectangle(intervals, intervals, 1.0, 1.0)
    })
}

/// Solves the problem on `mesh(intervals)` for every entry of `levels`, where `intervals`
/// is the number of grid intervals per side, and returns the refinement table.
///
/// # Errors
///
/// Returns the first error of any solve.
pub fn study_on<const D: usize, const N: usize>(
    levels: &[usize],
    path: Path,
    mesh: impl Fn(usize) -> Mesh<D, N>,
) -> Result<Vec<Row>, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N> + ErrorRule<D>,
{
    levels
        .iter()
        .map(|&intervals| {
            let mesh = mesh(intervals);
            let solution = solve_on(&mesh, path)?;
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
