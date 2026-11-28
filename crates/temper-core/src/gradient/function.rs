//! The contracts of a differentiable function: value, gradient and Hessian action.

use crate::gradient::Float;
use crate::gradient::vector::{add_scaled, copy_shifted};

/// A scalar function of a vector of `dim` unknowns that can report its gradient.
///
/// This is the interface between a problem and everything in this crate: the
/// finite-difference checks in [`check`](crate::gradient::check), the [`Lbfgs`](crate::gradient::Lbfgs)
/// minimizer and the [`Refinement`](crate::gradient::Refinement) of an annealed state.
///
/// # Contract
///
/// - Callers pass `x` and `gradient` with exactly [`dim`](Self::dim) entries and `scratch`
///   with at least [`scratch_len`](Self::scratch_len). The solvers of this crate check the
///   lengths before every call, so implementations may index without further checks.
/// - [`gradient`](Self::gradient) returns the same value as [`value`](Self::value) at the
///   same point, and writes the gradient of that value.
/// - A point where the function is not defined (an inverted element, a parameter outside
///   its domain) is reported by returning NaN or an infinity. The line search of
///   [`Lbfgs`](crate::gradient::Lbfgs) treats it as a rejected step.
/// - Both methods are pure: they depend on `x` and on the state of `self` only.
///
/// The methods are infallible on purpose, like the problem traits of `temper-san`: the
/// common failure, an undefined point, already has a representation in the value.
pub trait Differentiable<F> {
    /// Number of unknowns.
    fn dim(&self) -> usize;

    /// Number of scratch entries the methods of this trait need. Zero unless overridden.
    fn scratch_len(&self) -> usize {
        0
    }

    /// Returns the value of the function at `x`.
    fn value(&self, x: &[F], scratch: &mut [F]) -> F;

    /// Writes the gradient at `x` into `gradient` and returns the value at `x`.
    ///
    /// `gradient` is overwritten. Computing both together is what adjoint and hand-written
    /// gradients do anyway, so the solvers never ask for one without the other.
    fn gradient(&self, x: &[F], gradient: &mut [F], scratch: &mut [F]) -> F;
}

impl<F, P: Differentiable<F> + ?Sized> Differentiable<F> for &P {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn scratch_len(&self) -> usize {
        (**self).scratch_len()
    }

    fn value(&self, x: &[F], scratch: &mut [F]) -> F {
        (**self).value(x, scratch)
    }

    fn gradient(&self, x: &[F], gradient: &mut [F], scratch: &mut [F]) -> F {
        (**self).gradient(x, gradient, scratch)
    }
}

/// A [`Differentiable`] function that can apply its Hessian to a direction without forming
/// it.
///
/// The same length rules apply: `x`, `direction` and `out` have [`dim`](Differentiable::dim)
/// entries and `scratch` at least [`scratch_len`](Differentiable::scratch_len).
pub trait HessianVector<F>: Differentiable<F> {
    /// Writes `H(x) * direction` into `out`. `out` is overwritten.
    fn hessian_vector(&self, x: &[F], direction: &[F], out: &mut [F], scratch: &mut [F]);
}

impl<F, P: HessianVector<F> + ?Sized> HessianVector<F> for &P {
    fn hessian_vector(&self, x: &[F], direction: &[F], out: &mut [F], scratch: &mut [F]) {
        (**self).hessian_vector(x, direction, out, scratch);
    }
}

/// Gives any [`Differentiable`] function a Hessian action by central differences of its
/// gradient.
///
/// `H v ~ (g(x + h v) - g(x - h v)) / 2h`, two gradient evaluations per product, with a
/// truncation error of order `h^2`. Use it where a Hessian-vector product is wanted and
/// deriving one is not worth it, and compare analytic products against it in tests.
///
/// The wrapper needs two vectors of scratch beyond the function's own: it declares
/// `2 * dim + inner scratch` through [`scratch_len`](Differentiable::scratch_len).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DifferencedHessian<P, F> {
    /// The function whose gradient is differenced.
    function: P,
    /// Step length along the unit direction. Positive.
    step: F,
}

impl<P: Differentiable<F>, F: Float> DifferencedHessian<P, F> {
    /// Wraps `function` with a difference step of `step` along the normalized direction.
    ///
    /// The cube root of the machine epsilon, about `6e-6` for `f64`, balances truncation
    /// against rounding for a function of unit scale; [`default_step`](Self::default_step)
    /// returns it.
    #[must_use]
    pub const fn new(function: P, step: F) -> Self {
        Self { function, step }
    }

    /// The cube root of the machine epsilon of `F`.
    #[must_use]
    pub fn default_step() -> F {
        F::EPSILON.cbrt()
    }

    /// The wrapped function.
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.function
    }
}

impl<P: Differentiable<F>, F: Float> Differentiable<F> for DifferencedHessian<P, F> {
    fn dim(&self) -> usize {
        self.function.dim()
    }

    fn scratch_len(&self) -> usize {
        2 * self.function.dim() + self.function.scratch_len()
    }

    fn value(&self, x: &[F], scratch: &mut [F]) -> F {
        self.function.value(x, scratch)
    }

    fn gradient(&self, x: &[F], gradient: &mut [F], scratch: &mut [F]) -> F {
        self.function.gradient(x, gradient, scratch)
    }
}

impl<P: Differentiable<F>, F: Float> HessianVector<F> for DifferencedHessian<P, F> {
    fn hessian_vector(&self, x: &[F], direction: &[F], out: &mut [F], scratch: &mut [F]) {
        let dim = self.function.dim();
        let (point, rest) = scratch.split_at_mut(dim);
        let (backward, inner) = rest.split_at_mut(dim);
        let length = crate::gradient::vector::norm(direction);

        if length == F::ZERO {
            out.fill(F::ZERO);
            return;
        }

        let h = self.step / length;

        copy_shifted(point, x, h, direction);
        self.function.gradient(point, out, inner);
        copy_shifted(point, x, -h, direction);
        self.function.gradient(point, backward, inner);

        add_scaled(out, -F::ONE, backward);

        let half_inverse = F::ONE / (h + h);

        for entry in out.iter_mut() {
            *entry *= half_inverse;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DifferencedHessian, Differentiable, HessianVector};
    use crate::gradient::testing::Rosenbrock;

    /// The differenced Hessian action of the Rosenbrock function matches the analytic one.
    #[test]
    fn differenced_hessian_matches_analytic() {
        let exact = Rosenbrock::new(4);
        let differenced =
            DifferencedHessian::new(exact, DifferencedHessian::<Rosenbrock, f64>::default_step());
        let x = [0.3, -0.7, 1.2, 0.9];
        let direction = [0.5, 1.0, -0.25, 2.0];
        let mut expected = [0.0; 4];
        let mut actual = [0.0; 4];
        let mut scratch = [0.0; 8];

        exact.hessian_vector(&x, &direction, &mut expected, &mut []);
        differenced.hessian_vector(&x, &direction, &mut actual, &mut scratch);

        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() < 1e-6 * (1.0 + e.abs()), "{a} vs {e}");
        }

        assert_eq!(differenced.scratch_len(), 8);
    }

    /// A zero direction gives a zero product without evaluating anything.
    #[test]
    fn zero_direction_gives_zero() {
        let differenced = DifferencedHessian::new(Rosenbrock::new(2), 1e-5);
        let mut out = [1.0; 2];
        let mut scratch = [0.0; 4];

        differenced.hessian_vector(&[1.0, 1.0], &[0.0, 0.0], &mut out, &mut scratch);

        assert_eq!(out, [0.0, 0.0]);
    }
}
