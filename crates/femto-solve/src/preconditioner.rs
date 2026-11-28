//! Preconditioners for the Krylov solvers.
//!
//! | Preconditioner | Needs | Cost per application |
//! |---|---|---|
//! | [`Identity`] | nothing | none |
//! | [`Jacobi`] | the operator's diagonal | one vector |
//! | [`IncompleteCholesky`] | an assembled [`CsrView`](crate::CsrView) | two triangular solves |

mod incomplete_cholesky;
mod jacobi;

pub use incomplete_cholesky::IncompleteCholesky;
pub use jacobi::Jacobi;

use femto_core::Error;

/// An approximation of the inverse of an operator, applied to a residual.
///
/// For the conjugate gradient method the preconditioner must itself be symmetric positive
/// definite.
pub trait Preconditioner<S> {
    /// `true` if the preconditioner does nothing.
    ///
    /// The solver then skips the application and needs one work vector less.
    const IS_IDENTITY: bool = false;

    /// Writes the preconditioned residual `M^-1 r` into `out`. `out` is overwritten.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the slices do not match the preconditioner.
    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error>;
}

/// No preconditioning: plain conjugate gradients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Identity;

impl<S: Copy> Preconditioner<S> for Identity {
    const IS_IDENTITY: bool = true;

    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error> {
        femto_core::ensure_len(residual.len(), out.len())?;
        out.copy_from_slice(residual);

        Ok(())
    }
}

impl<S, M: Preconditioner<S> + ?Sized> Preconditioner<S> for &M {
    const IS_IDENTITY: bool = M::IS_IDENTITY;

    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error> {
        (**self).apply(residual, out)
    }
}
