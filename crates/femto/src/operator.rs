//! The operator contracts solvers work against.
//!
//! - [`LinearOperator`]: `y = A x`. Implemented by an assembled sparse matrix and by a
//!   matrix-free loop over elements alike.
//! - [`ResidualOperator`]: `r = R(x)`, the out-of-balance force of a nonlinear problem.
//! - [`JacobianAction`]: `y = dR/dx(x) * d`, the linearization a Newton-Krylov solver needs,
//!   without a matrix.
//! - [`Constrained`]: wraps a [`LinearOperator`] and a
//!   [`DofMask`](crate::boundary::DofMask) into the operator of the Dirichlet problem.
//!
//! # Scratch memory
//!
//! Operators take `&self` and never allocate. An operator that needs temporary vectors
//! declares how many entries through `scratch_len` and receives them with every call. The
//! caller, typically a solver workspace, owns that memory. The contents of the scratch
//! slice are unspecified on entry and on exit.

mod constrained;

pub use constrained::Constrained;

use crate::Error;

/// A linear map `x -> A x` on vectors of a fixed length.
pub trait LinearOperator<S> {
    /// Length of the vectors the operator maps from and to.
    fn dim(&self) -> usize;

    /// Number of scratch entries [`apply`](Self::apply) needs. Zero unless overridden.
    fn scratch_len(&self) -> usize {
        0
    }

    /// Writes `A x` into `out`. `out` is overwritten.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x` or `out` does not have [`dim`](Self::dim)
    /// entries, and an [`Error::Core`] workspace error if `scratch` has fewer than
    /// [`scratch_len`](Self::scratch_len) entries. Implementations may report further
    /// errors of their own, such as a degenerate element met during a matrix-free sweep.
    fn apply(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error>;
}

impl<S, A: LinearOperator<S> + ?Sized> LinearOperator<S> for &A {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn scratch_len(&self) -> usize {
        (**self).scratch_len()
    }

    fn apply(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        (**self).apply(x, out, scratch)
    }
}

/// A nonlinear map `x -> R(x)` whose root is the solution of a problem.
///
/// For a mechanical system `R` is the internal force minus the external force.
pub trait ResidualOperator<S> {
    /// Length of the state and residual vectors.
    fn dim(&self) -> usize;

    /// Number of scratch entries the methods of this trait need. Zero unless overridden.
    fn scratch_len(&self) -> usize {
        0
    }

    /// Writes `R(x)` into `out`. `out` is overwritten.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x` or `out` does not have [`dim`](Self::dim)
    /// entries, and an [`Error::Core`] workspace error if `scratch` is too small.
    /// Implementations report states they cannot evaluate, such as an inverted element,
    /// with errors of their own.
    fn residual(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error>;
}

impl<S, P: ResidualOperator<S> + ?Sized> ResidualOperator<S> for &P {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn scratch_len(&self) -> usize {
        (**self).scratch_len()
    }

    fn residual(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        (**self).residual(x, out, scratch)
    }
}

/// A [`ResidualOperator`] that can apply its Jacobian to a direction without forming it.
pub trait JacobianAction<S>: ResidualOperator<S> {
    /// Writes `dR/dx(x) * direction` into `out`. `out` is overwritten.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x`, `direction` or `out` does not have
    /// [`dim`](ResidualOperator::dim) entries, and an [`Error::Core`] workspace error if
    /// `scratch` is too small.
    fn apply_jacobian(
        &self,
        x: &[S],
        direction: &[S],
        out: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error>;
}

impl<S, P: JacobianAction<S> + ?Sized> JacobianAction<S> for &P {
    fn apply_jacobian(
        &self,
        x: &[S],
        direction: &[S],
        out: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error> {
        (**self).apply_jacobian(x, direction, out, scratch)
    }
}

/// Splits `len` entries off the front of a scratch slice.
///
/// # Errors
///
/// Returns [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if
/// `scratch` has fewer than `len` entries.
pub fn split_scratch<S>(scratch: &mut [S], len: usize) -> Result<(&mut [S], &mut [S]), Error> {
    let provided = scratch.len();

    scratch
        .split_at_mut_checked(len)
        .ok_or(Error::Core(tempering_core::Error::WorkspaceTooSmall {
            required: len,
            provided,
        }))
}
