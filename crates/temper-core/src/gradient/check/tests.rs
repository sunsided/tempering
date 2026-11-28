//! Tests of the finite-difference checks against functions with known derivatives.

use super::{
    Discrepancy, default_step, directional, gradient, gradient_workspace_len, hessian_vector,
    hessian_vector_workspace_len,
};
use crate::gradient::testing::Rosenbrock;
use crate::gradient::{Differentiable, Error, HessianVector};

/// The Rosenbrock function with its gradient entry `broken` off by one.
struct BrokenGradient {
    /// The correct function.
    inner: Rosenbrock,
    /// Index of the wrong entry.
    broken: usize,
}

impl Differentiable<f64> for BrokenGradient {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn value(&self, x: &[f64], scratch: &mut [f64]) -> f64 {
        self.inner.value(x, scratch)
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        let value = self.inner.gradient(x, gradient, scratch);
        gradient[self.broken] += 1.0;

        value
    }
}

impl HessianVector<f64> for BrokenGradient {
    fn hessian_vector(&self, x: &[f64], direction: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        self.inner.hessian_vector(x, direction, out, scratch);
        out[self.broken] += 1.0;
    }
}

/// A point away from the minimum where every derivative entry is non-trivial.
const POINT: [f64; 5] = [0.4, -0.8, 1.3, 0.2, -1.1];

/// A direction with entries of both signs.
const DIRECTION: [f64; 5] = [1.0, -0.5, 0.25, 2.0, -1.5];

/// A correct gradient passes the coordinate check with a tight tolerance.
#[test]
fn correct_gradient_passes() {
    let function = Rosenbrock::new(5);
    let mut workspace = [0.0; 10];

    let report = gradient(&function, &POINT, default_step(), &mut workspace).unwrap();

    assert!(report.is_within(1e-8), "{report:?}");
    assert_eq!(gradient_workspace_len(&function), 10);
}

/// A wrong gradient entry is found and named.
#[test]
fn wrong_gradient_entry_is_named() {
    let function = BrokenGradient {
        inner: Rosenbrock::new(5),
        broken: 3,
    };
    let mut workspace = [0.0; 10];

    let report = gradient(&function, &POINT, default_step(), &mut workspace).unwrap();

    assert!(!report.is_within(1e-4));
    assert_eq!(report.worst, 3);
    assert!((report.absolute - 1.0).abs() < 1e-6);
}

/// The directional check passes for a correct gradient and fails for a wrong one.
#[test]
fn directional_check_separates_right_from_wrong() {
    let correct = Rosenbrock::new(5);
    let broken = BrokenGradient {
        inner: correct,
        broken: 0,
    };
    let mut workspace = [0.0; 10];

    let good = directional(&correct, &POINT, &DIRECTION, default_step(), &mut workspace).unwrap();
    let bad = directional(&broken, &POINT, &DIRECTION, default_step(), &mut workspace).unwrap();

    assert!(good.is_within(1e-8), "{good:?}");
    assert!(!bad.is_within(1e-4), "{bad:?}");
}

/// The Hessian-vector check passes for the analytic product and fails for a wrong one.
#[test]
fn hessian_vector_check_separates_right_from_wrong() {
    let correct = Rosenbrock::new(5);
    let broken = BrokenGradient {
        inner: correct,
        broken: 2,
    };
    let mut workspace = [0.0; 20];

    let good =
        hessian_vector(&correct, &POINT, &DIRECTION, default_step(), &mut workspace).unwrap();
    let bad = hessian_vector(&broken, &POINT, &DIRECTION, default_step(), &mut workspace).unwrap();

    assert!(good.is_within(1e-7), "{good:?}");
    assert_eq!(bad.worst, 2);
    assert_eq!(hessian_vector_workspace_len(&correct), 20);
}

/// Wrong lengths, short workspaces and zero directions are reported, not panicked on.
#[test]
fn invalid_input_is_reported() {
    let function = Rosenbrock::new(5);
    let mut workspace = [0.0; 20];

    assert!(matches!(
        gradient(&function, &[0.0; 4], 1e-5, &mut workspace),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        gradient(&function, &POINT, 1e-5, &mut workspace[..9]),
        Err(Error::Core(crate::Error::WorkspaceTooSmall { .. }))
    ));
    assert_eq!(
        directional(&function, &POINT, &[0.0; 5], 1e-5, &mut workspace),
        Err(Error::NonFinite)
    );
    assert_eq!(
        hessian_vector(&function, &POINT, &[f64::NAN; 5], 1e-5, &mut workspace),
        Err(Error::NonFinite)
    );
}

/// A zero derivative compared with a zero estimate is a perfect match, not a division by
/// zero.
#[test]
fn zero_against_zero_is_exact() {
    let report = Discrepancy::new(0.0, 0.0, 0);

    assert_eq!(report.relative, 0.0);
    assert!(report.is_within(0.0));
}

/// The checks work in single precision with the matching default step.
#[test]
fn single_precision() {
    /// `f(x) = sum x[i]^3`.
    struct Cubes;

    impl Differentiable<f32> for Cubes {
        fn dim(&self) -> usize {
            3
        }

        fn value(&self, x: &[f32], _scratch: &mut [f32]) -> f32 {
            x.iter().map(|v| v * v * v).sum()
        }

        fn gradient(&self, x: &[f32], gradient: &mut [f32], scratch: &mut [f32]) -> f32 {
            for (g, v) in gradient.iter_mut().zip(x) {
                *g = 3.0 * v * v;
            }

            self.value(x, scratch)
        }
    }

    let mut workspace = [0.0_f32; 6];
    let report = gradient(&Cubes, &[0.5, -1.0, 2.0], default_step(), &mut workspace).unwrap();

    assert!(report.is_within(1e-3), "{report:?}");
}
