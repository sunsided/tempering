//! Property tests on random quadratics `1/2 x^T A x - b^T x` with `A = L L^T + I`.

use proptest::prelude::*;
use tempering_core::gradient::{Differentiable, HessianVector, Lbfgs, LbfgsConfig, check};
use tempering_core::{Budget, StopReason};

/// A dense quadratic with a symmetric positive definite matrix.
#[derive(Debug, Clone)]
struct Quadratic {
    /// The matrix, row by row, `dim * dim` entries.
    matrix: Vec<f64>,
    /// The linear term.
    rhs: Vec<f64>,
}

impl Quadratic {
    /// Builds `A = L L^T + I` from the lower-triangular entries in `factor` and `b`.
    fn new(dim: usize, factor: &[f64], rhs: Vec<f64>) -> Self {
        let mut matrix = vec![0.0; dim * dim];

        for row in 0..dim {
            for column in 0..dim {
                let mut sum = if row == column { 1.0 } else { 0.0 };

                for k in 0..=row.min(column) {
                    sum += factor[row * dim + k] * factor[column * dim + k];
                }

                matrix[row * dim + column] = sum;
            }
        }

        Self { matrix, rhs }
    }

    /// Writes `A x` into `out`.
    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        let dim = self.rhs.len();

        for (row, entry) in out.iter_mut().enumerate() {
            *entry = (0..dim)
                .map(|column| self.matrix[row * dim + column] * x[column])
                .sum();
        }
    }
}

impl Differentiable<f64> for Quadratic {
    fn dim(&self) -> usize {
        self.rhs.len()
    }

    fn scratch_len(&self) -> usize {
        self.rhs.len()
    }

    fn value(&self, x: &[f64], scratch: &mut [f64]) -> f64 {
        let scratch = &mut scratch[..self.rhs.len()];
        self.multiply(x, scratch);

        x.iter()
            .zip(scratch.iter())
            .zip(&self.rhs)
            .map(|((&xi, &ax), &b)| 0.5 * xi * ax - b * xi)
            .sum()
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        self.multiply(x, gradient);

        for (g, &b) in gradient.iter_mut().zip(&self.rhs) {
            *g -= b;
        }

        self.value(x, scratch)
    }
}

impl HessianVector<f64> for Quadratic {
    fn hessian_vector(&self, _x: &[f64], direction: &[f64], out: &mut [f64], _scratch: &mut [f64]) {
        self.multiply(direction, out);
    }
}

/// A random quadratic of two to eight unknowns together with a point.
fn quadratic_and_point() -> impl Strategy<Value = (Quadratic, Vec<f64>)> {
    (2_usize..=8).prop_flat_map(|dim| {
        (
            prop::collection::vec(-1.0..1.0_f64, dim * dim),
            prop::collection::vec(-3.0..3.0_f64, dim),
            prop::collection::vec(-2.0..2.0_f64, dim),
        )
            .prop_map(move |(factor, rhs, point)| (Quadratic::new(dim, &factor, rhs), point))
    })
}

proptest! {
    /// The analytic gradient and Hessian action pass the finite-difference checks.
    #[test]
    fn derivatives_pass_the_checks((function, point) in quadratic_and_point()) {
        let dim = function.dim();
        let mut workspace = vec![0.0; check::hessian_vector_workspace_len(&function)];
        let direction: Vec<f64> = (0..dim).map(|i| 1.0 - 0.3 * f64::from(u32::try_from(i).unwrap())).collect();

        let gradient = check::gradient(&function, &point, check::default_step(), &mut workspace).unwrap();
        let hessian = check::hessian_vector(&function, &point, &direction, check::default_step(), &mut workspace).unwrap();

        prop_assert!(gradient.is_within(1e-7), "{:?}", gradient);
        prop_assert!(hessian.is_within(1e-7), "{:?}", hessian);
    }

    /// L-BFGS solves `A x = b` to the requested gradient tolerance.
    #[test]
    fn lbfgs_solves_the_linear_system((function, start) in quadratic_and_point()) {
        let mut solver = Lbfgs::new(LbfgsConfig::new(1e-9)).unwrap();
        let mut workspace = vec![0.0; solver.workspace_len(&function)];
        let mut x = start;

        let progress = solver
            .advance(&function, &mut x, &mut workspace, &mut Budget::Evaluations(10_000))
            .unwrap();

        let mut residual = vec![0.0; function.dim()];
        function.multiply(&x, &mut residual);
        let worst = residual
            .iter()
            .zip(&function.rhs)
            .map(|(ax, b)| (ax - b).abs())
            .fold(0.0, f64::max);

        prop_assert_eq!(progress.stop, StopReason::Converged);
        prop_assert!(worst <= 1e-9, "residual {}", worst);
    }
}
