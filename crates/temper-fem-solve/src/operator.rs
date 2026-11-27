//! What solvers need from an operator beyond applying it.

use temper_fem_core::operator::{Constrained, LinearOperator};
use temper_fem_core::{Error, Scalar, ensure_len};

/// A [`LinearOperator`] that can report its main diagonal.
///
/// The diagonal is all a Jacobi preconditioner needs. An assembled matrix reads it off its
/// entries; a matrix-free operator sums the diagonals of its element matrices.
pub trait Diagonal<S>: LinearOperator<S> {
    /// Writes the main diagonal into `out`. `out` is overwritten.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `out` does not have
    /// [`dim`](LinearOperator::dim) entries. Implementations may report further errors of
    /// their own, such as a degenerate element.
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error>;
}

impl<S, A: Diagonal<S> + ?Sized> Diagonal<S> for &A {
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        (**self).diagonal(out)
    }
}

/// The diagonal of a constrained operator is the diagonal of the wrapped operator on the
/// free degrees of freedom and one on the constrained ones.
impl<S: Scalar, A: Diagonal<S>> Diagonal<S> for Constrained<'_, A> {
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), out.len())?;
        self.inner().diagonal(out)?;

        for (entry, &constrained) in out.iter_mut().zip(self.mask().flags()) {
            if constrained {
                *entry = S::ONE;
            }
        }

        Ok(())
    }
}
