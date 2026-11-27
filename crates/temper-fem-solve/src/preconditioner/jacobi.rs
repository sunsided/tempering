//! Diagonal (Jacobi) preconditioning.

use temper_fem_core::{Error, Scalar, ensure_len};

use super::Preconditioner;
use crate::Diagonal;

/// The Jacobi preconditioner: division by the main diagonal of the operator.
///
/// It costs one vector of storage and one multiplication per entry, and it removes the
/// effect of badly scaled rows: strongly varying cell sizes, mixed materials, or a
/// [`Constrained`](temper_fem_core::operator::Constrained) operator whose identity rows
/// have a different magnitude than the stiffness. It does not change how the iteration
/// count grows with mesh refinement.
///
/// # Examples
///
/// ```
/// use temper_fem_solve::CsrView;
/// use temper_fem_solve::preconditioner::{Jacobi, Preconditioner};
///
/// let matrix = CsrView::new(&[0_u32, 1, 2], &[0, 1], &[2.0_f64, 4.0])?;
/// let mut storage = [0.0; 2];
/// let jacobi = Jacobi::new(&matrix, &mut storage)?;
/// let mut out = [0.0; 2];
///
/// jacobi.apply(&[1.0, 1.0], &mut out)?;
///
/// assert_eq!(out, [0.5, 0.25]);
/// # Ok::<(), temper_fem_solve::Error>(())
/// ```
#[derive(Debug)]
pub struct Jacobi<'a, S> {
    /// Reciprocals of the operator's diagonal entries. All positive and finite.
    inverse_diagonal: &'a [S],
}

impl<'a, S: Scalar> Jacobi<'a, S> {
    /// Builds the preconditioner of `operator` in caller-provided `storage`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `storage` does not have one entry per
    /// degree of freedom, [`Error::NotPositiveDefinite`] if a diagonal entry is not
    /// positive and finite, and any error of [`Diagonal::diagonal`].
    pub fn new<A: Diagonal<S>>(operator: &A, storage: &'a mut [S]) -> Result<Self, Error> {
        ensure_len(operator.dim(), storage.len())?;
        operator.diagonal(storage)?;

        Self::from_diagonal(storage)
    }

    /// Builds the preconditioner from a diagonal the caller already has, inverting it in
    /// place.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if an entry is not positive and finite. The
    /// storage is partially inverted in that case.
    pub fn from_diagonal(diagonal: &'a mut [S]) -> Result<Self, Error> {
        for entry in diagonal.iter_mut() {
            let inverse = S::ONE / *entry;

            if !(*entry > S::ZERO && inverse.is_finite() && inverse > S::ZERO) {
                return Err(Error::NotPositiveDefinite);
            }

            *entry = inverse;
        }

        Ok(Self {
            inverse_diagonal: diagonal,
        })
    }
}

impl<S: Scalar> Preconditioner<S> for Jacobi<'_, S> {
    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.inverse_diagonal.len(), residual.len())?;
        ensure_len(self.inverse_diagonal.len(), out.len())?;

        for ((entry, &value), &inverse) in out.iter_mut().zip(residual).zip(self.inverse_diagonal) {
            *entry = value * inverse;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use temper_fem_core::Error;

    use super::Jacobi;
    use crate::preconditioner::{Identity, Preconditioner};
    use crate::testing::assert_all_close;

    /// The preconditioner divides by the diagonal.
    #[test]
    fn apply_divides_by_the_diagonal() {
        let mut diagonal = [2.0, 8.0, 0.5];
        let jacobi = Jacobi::from_diagonal(&mut diagonal).unwrap();
        let mut out = [0.0; 3];

        jacobi.apply(&[4.0, 4.0, 4.0], &mut out).unwrap();

        assert_all_close(&out, &[2.0, 0.5, 8.0], 0.0);
        assert!(jacobi.apply(&[1.0; 2], &mut out).is_err());
    }

    /// Zero, negative, NaN and infinite diagonal entries are rejected.
    #[test]
    fn non_positive_diagonals_are_rejected() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut diagonal = [1.0, bad];

            assert_eq!(
                Jacobi::from_diagonal(&mut diagonal).err(),
                Some(Error::NotPositiveDefinite)
            );
        }
    }

    /// The identity copies its input and flags itself.
    #[test]
    fn identity_copies() {
        let mut out = [0.0; 2];

        Preconditioner::<f64>::apply(&Identity, &[3.0, 4.0], &mut out).unwrap();

        assert_all_close(&out, &[3.0, 4.0], 0.0);
        const { assert!(<Identity as Preconditioner<f64>>::IS_IDENTITY) };
        const { assert!(!<Jacobi<'_, f64> as Preconditioner<f64>>::IS_IDENTITY) };
    }
}
