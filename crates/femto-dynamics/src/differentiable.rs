//! The bridge from an [`Objective`] to the contracts of `temper-gradient`.
//!
//! With the `gradient` feature, any objective of this crate, an [`ElasticBody`](crate::ElasticBody),
//! a [`StaticProblem`](crate::StaticProblem) or a problem of the caller's own, can be
//! checked against finite differences with `temper_gradient::check` and minimized with
//! `temper_gradient::Lbfgs`, which needs gradients only.

use femto_core::Scalar;
use temper_gradient::{Differentiable, Float, HessianVector};

use crate::Objective;

/// An [`Objective`] seen as a [`Differentiable`] function with a [`HessianVector`] product.
///
/// The gradient is the objective's [`residual`](femto_core::operator::ResidualOperator::residual) and the
/// Hessian action its [`apply_jacobian`](femto_core::operator::JacobianAction::apply_jacobian). Where the
/// objective reports an error, typically an inverted element, the value is NaN, which
/// `temper-gradient` treats as a point where the function is undefined; the gradient and
/// the product are NaN as well.
///
/// # Examples
///
/// ```
/// use femto_core::material::LinearIsotropic;
/// use femto_core::mesh::MeshView;
/// use femto_dynamics::material::StableNeoHookean;
/// use femto_dynamics::{AsDifferentiable, ElasticBody};
/// use temper_gradient::check;
///
/// let nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// let cells = [[0_u32, 1, 2, 3]];
/// let material = StableNeoHookean::new(&LinearIsotropic::from_young_poisson(10.0, 0.3)?)?;
/// let body = AsDifferentiable::new(ElasticBody::new(MeshView::new(&nodes, &cells)?, material));
///
/// let stretched = [0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.0, 0.9, 0.0, 0.05, 0.0, 1.1];
/// let mut workspace = [0.0; 24];
/// let report = check::gradient(&body, &stretched, check::default_step(), &mut workspace)
///     .expect("workspace and point have the right lengths");
///
/// assert!(report.is_within(1e-6));
/// # Ok::<(), femto_dynamics::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsDifferentiable<P> {
    /// The wrapped objective.
    objective: P,
}

impl<P> AsDifferentiable<P> {
    /// Wraps an objective.
    #[must_use]
    pub const fn new(objective: P) -> Self {
        Self { objective }
    }

    /// The wrapped objective.
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.objective
    }

    /// Unwraps the objective.
    #[must_use]
    pub fn into_inner(self) -> P {
        self.objective
    }
}

impl<S: Scalar + Float, P: Objective<S>> Differentiable<S> for AsDifferentiable<P> {
    fn dim(&self) -> usize {
        self.objective.dim()
    }

    fn scratch_len(&self) -> usize {
        self.objective.scratch_len()
    }

    fn value(&self, x: &[S], scratch: &mut [S]) -> S {
        self.objective
            .value(x, scratch)
            .unwrap_or(<S as Float>::NAN)
    }

    fn gradient(&self, x: &[S], gradient: &mut [S], scratch: &mut [S]) -> S {
        if self.objective.residual(x, gradient, scratch).is_err() {
            gradient.fill(<S as Float>::NAN);
            return <S as Float>::NAN;
        }

        self.value(x, scratch)
    }
}

impl<S: Scalar + Float, P: Objective<S>> HessianVector<S> for AsDifferentiable<P> {
    fn hessian_vector(&self, x: &[S], direction: &[S], out: &mut [S], scratch: &mut [S]) {
        if self
            .objective
            .apply_jacobian(x, direction, out, scratch)
            .is_err()
        {
            out.fill(<S as Float>::NAN);
        }
    }
}

#[cfg(test)]
mod tests;
