//! Scalar functions with a gradient and a Hessian action.

use femto_core::operator::{JacobianAction, LinearOperator, ResidualOperator};
use femto_core::{Error, Scalar, ensure_len};

/// A scalar function of a vector whose gradient is the operator's residual and whose
/// Hessian action is the operator's Jacobian action.
///
/// This is what [`Newton`](crate::Newton) minimizes. The value is the merit function of
/// its line search, which is what makes the solver robust far from the solution: a step is
/// only accepted if it lowers the value.
pub trait Objective<S>: JacobianAction<S> {
    /// Returns the value of the function at `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x` does not have
    /// [`dim`](ResidualOperator::dim) entries, an [`Error::Core`] workspace error if
    /// `scratch` is too small, and [`Error::InvertedElement`] if the function cannot be
    /// evaluated at `x`. The line search treats the last as a rejected step.
    fn value(&self, x: &[S], scratch: &mut [S]) -> Result<S, Error>;

    /// Writes the main diagonal of the Hessian at `x` into `out`. `out` is overwritten.
    ///
    /// [`Newton`](crate::Newton) builds its Jacobi preconditioner from it and charges it as
    /// one sweep, like a gradient. Entries may be zero or negative where the function is
    /// not convex; the solver replaces those.
    ///
    /// # Errors
    ///
    /// The same as [`apply_jacobian`](JacobianAction::apply_jacobian).
    fn hessian_diagonal(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error>;
}

impl<S, P: Objective<S> + ?Sized> Objective<S> for &P {
    fn value(&self, x: &[S], scratch: &mut [S]) -> Result<S, Error> {
        (**self).value(x, scratch)
    }

    fn hessian_diagonal(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        (**self).hessian_diagonal(x, out, scratch)
    }
}

/// A static equilibrium problem: an energy minus the work of a constant load.
///
/// The value is `E(x) - f . x`, its gradient the out-of-balance force `grad E(x) - f`, and
/// its Hessian that of `E`. Minimizing it with [`Newton`](crate::Newton) finds the
/// deformed shape under dead loads.
#[derive(Debug, Clone, Copy)]
pub struct StaticProblem<'a, S, E> {
    /// The stored energy, for example an [`ElasticBody`](crate::ElasticBody).
    energy: E,
    /// The external force on every degree of freedom.
    load: &'a [S],
}

impl<'a, S, E: Objective<S>> StaticProblem<'a, S, E> {
    /// Combines an energy with a load vector.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `load` does not have one entry per degree
    /// of freedom of `energy`.
    pub fn new(energy: E, load: &'a [S]) -> Result<Self, Error> {
        ensure_len(energy.dim(), load.len())?;

        Ok(Self { energy, load })
    }
}

impl<S: Scalar, E: Objective<S>> ResidualOperator<S> for StaticProblem<'_, S, E> {
    fn dim(&self) -> usize {
        self.energy.dim()
    }

    fn scratch_len(&self) -> usize {
        self.energy.scratch_len()
    }

    fn residual(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        self.energy.residual(x, out, scratch)?;

        for (entry, &force) in out.iter_mut().zip(self.load) {
            *entry -= force;
        }

        Ok(())
    }
}

impl<S: Scalar, E: Objective<S>> JacobianAction<S> for StaticProblem<'_, S, E> {
    fn apply_jacobian(
        &self,
        x: &[S],
        direction: &[S],
        out: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error> {
        self.energy.apply_jacobian(x, direction, out, scratch)
    }
}

impl<S: Scalar, E: Objective<S>> Objective<S> for StaticProblem<'_, S, E> {
    fn value(&self, x: &[S], scratch: &mut [S]) -> Result<S, Error> {
        let stored = self.energy.value(x, scratch)?;
        let work = x
            .iter()
            .zip(self.load)
            .fold(S::ZERO, |sum, (&position, &force)| sum + position * force);

        Ok(stored - work)
    }

    fn hessian_diagonal(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        self.energy.hessian_diagonal(x, out, scratch)
    }
}

/// The Hessian of an [`Objective`] at a fixed point, as a [`LinearOperator`].
///
/// This is the system matrix of a Newton step, applied without being formed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Linearized<'a, S, P> {
    /// The function whose Hessian is applied.
    pub(crate) problem: &'a P,
    /// The point of linearization.
    pub(crate) point: &'a [S],
}

impl<S, P: Objective<S>> LinearOperator<S> for Linearized<'_, S, P> {
    fn dim(&self) -> usize {
        self.problem.dim()
    }

    fn scratch_len(&self) -> usize {
        self.problem.scratch_len()
    }

    fn apply(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        self.problem.apply_jacobian(self.point, x, out, scratch)
    }
}
