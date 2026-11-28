//! Sparse direct solvers over slices.

use crate::boundary::DofMask;
use crate::solve::CsrView;
use crate::{Index, Scalar, ensure_len};
use faer::linalg::solvers::{ShapeCore, Solve};
use faer::sparse::SparseColMatRef;
use faer::sparse::linalg::solvers::{Llt, Lu as SparseLu};
use faer::traits::RealField;
use faer::{ColMut, Side};

use crate::faer::Error;
use crate::faer::convert::{constrained_cols, sparse_cols};

/// A sparse Cholesky factorization `L Lᵀ` of a symmetric positive definite matrix.
///
/// The direct alternative to
/// [`ConjugateGradient`](crate::solve::ConjugateGradient): factor once, then solve any number
/// of right-hand sides at the cost of two triangular solves each. `faer` picks a
/// fill-reducing ordering and reads only the lower triangle, so the matrix is taken to be
/// symmetric without a check.
///
/// The work is not budgeted and not resumable. Stiffness matrices of pure Neumann problems
/// are singular; constrain at least the rigid body modes, see [`constrained`](Self::constrained).
///
/// # Examples
///
/// A bar of three nodes, fixed at both ends, with a unit load in the middle:
///
/// ```
/// use femto::boundary::DofMask;
/// use femto::faer::Cholesky;
/// use femto::solve::CsrView;
///
/// let stiffness = CsrView::new(
///     &[0_u32, 2, 5, 7],
///     &[0, 1, 0, 1, 2, 1, 2],
///     &[1.0_f64, -1.0, -1.0, 2.0, -1.0, -1.0, 1.0],
/// )?;
/// let factor = Cholesky::constrained(&stiffness, DofMask::new(&[true, false, true]))?;
///
/// let mut x = [0.0, 1.0, 0.0];
/// factor.solve_in_place(&mut x)?;
///
/// assert!((x[1] - 0.5).abs() < 1e-14);
/// assert_eq!((x[0], x[2]), (0.0, 0.0));
/// # Ok::<(), femto::faer::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Cholesky<S> {
    /// The numeric factor together with its symbolic structure.
    factor: Llt<usize, S>,
}

impl<S: Scalar + RealField> Cholesky<S> {
    /// Factors an assembled matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if a pivot is zero or negative, and
    /// [`Error::OutOfMemory`] or [`Error::IndexOverflow`] if the factor does not fit.
    pub fn new<I: Index>(matrix: &CsrView<'_, S, I>) -> Result<Self, Error> {
        Self::from_faer(sparse_cols(matrix)?.as_ref())
    }

    /// Factors `P A P + (I - P)`: the assembled matrix `A` with the Dirichlet `mask`
    /// applied, see [`constrained_cols`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Fem`] with a dimension mismatch if the mask does not cover one flag
    /// per row, and otherwise the errors of [`new`](Self::new).
    pub fn constrained<I: Index>(
        matrix: &CsrView<'_, S, I>,
        mask: DofMask<'_>,
    ) -> Result<Self, Error> {
        Self::from_faer(constrained_cols(matrix, mask)?.as_ref())
    }

    /// Factors a matrix that already lives in `faer`. Only its lower triangle is read.
    ///
    /// # Errors
    ///
    /// The same as [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// Panics if the matrix is not square.
    pub fn from_faer(matrix: SparseColMatRef<'_, usize, S>) -> Result<Self, Error> {
        Ok(Self {
            factor: matrix.sp_cholesky(Side::Lower)?,
        })
    }

    /// Number of rows, which equals the number of columns.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.factor.nrows()
    }

    /// Overwrites the right-hand side `x` with the solution of `A x = rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Fem`] with a dimension mismatch if `x` does not have
    /// [`dim`](Self::dim) entries, and [`Error::NonFiniteSolution`] if the result contains
    /// NaN or an infinity. `x` holds the non-finite result in that case.
    pub fn solve_in_place(&self, x: &mut [S]) -> Result<(), Error> {
        solve_in_place(&self.factor, x)
    }

    /// The factorization as `faer` holds it, for everything this wrapper does not offer.
    #[must_use]
    pub const fn as_faer(&self) -> &Llt<usize, S> {
        &self.factor
    }
}

/// A sparse LU factorization with partial pivoting of a square matrix.
///
/// Use it where [`Cholesky`] does not apply: matrices that are not symmetric or not positive
/// definite, such as saddle point systems or operators with convection. It costs more memory
/// and time than Cholesky on a matrix both can factor.
///
/// A matrix that is singular only numerically is not detected while factoring; the solve
/// then reports [`Error::NonFiniteSolution`], or returns a solution dominated by rounding
/// errors if the pivots are merely tiny.
///
/// # Examples
///
/// ```
/// use femto::faer::Lu;
/// use femto::solve::CsrView;
///
/// // [ 0 2 ]       [ 4 ]
/// // [ 1 1 ] x  =  [ 3 ]
/// let matrix = CsrView::new(&[0_u32, 1, 3], &[1, 0, 1], &[2.0_f64, 1.0, 1.0])?;
/// let factor = Lu::new(&matrix)?;
///
/// let mut x = [4.0, 3.0];
/// factor.solve_in_place(&mut x)?;
///
/// assert_eq!(x, [1.0, 2.0]);
/// # Ok::<(), femto::faer::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Lu<S> {
    /// The numeric factors together with their symbolic structure and the pivoting.
    factor: SparseLu<usize, S>,
}

impl<S: Scalar + RealField> Lu<S> {
    /// Factors an assembled matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::StructurallySingular`] if the pattern admits no pivot sequence, and
    /// [`Error::OutOfMemory`] or [`Error::IndexOverflow`] if the factors do not fit.
    pub fn new<I: Index>(matrix: &CsrView<'_, S, I>) -> Result<Self, Error> {
        Self::from_faer(sparse_cols(matrix)?.as_ref())
    }

    /// Factors `P A P + (I - P)`: the assembled matrix `A` with the Dirichlet `mask`
    /// applied, see [`constrained_cols`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Fem`] with a dimension mismatch if the mask does not cover one flag
    /// per row, and otherwise the errors of [`new`](Self::new).
    pub fn constrained<I: Index>(
        matrix: &CsrView<'_, S, I>,
        mask: DofMask<'_>,
    ) -> Result<Self, Error> {
        Self::from_faer(constrained_cols(matrix, mask)?.as_ref())
    }

    /// Factors a matrix that already lives in `faer`.
    ///
    /// # Errors
    ///
    /// The same as [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// Panics if the matrix is not square.
    pub fn from_faer(matrix: SparseColMatRef<'_, usize, S>) -> Result<Self, Error> {
        Ok(Self {
            factor: matrix.sp_lu()?,
        })
    }

    /// Number of rows, which equals the number of columns.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.factor.nrows()
    }

    /// Overwrites the right-hand side `x` with the solution of `A x = rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Fem`] with a dimension mismatch if `x` does not have
    /// [`dim`](Self::dim) entries, and [`Error::NonFiniteSolution`] if the result contains
    /// NaN or an infinity. `x` holds the non-finite result in that case.
    pub fn solve_in_place(&self, x: &mut [S]) -> Result<(), Error> {
        solve_in_place(&self.factor, x)
    }

    /// The factorization as `faer` holds it, for everything this wrapper does not offer.
    #[must_use]
    pub const fn as_faer(&self) -> &SparseLu<usize, S> {
        &self.factor
    }
}

/// Solves with any `faer` factorization, on a slice, and rejects non-finite results.
///
/// # Errors
///
/// Returns [`Error::Fem`] with a dimension mismatch if `x` does not match the factorization
/// and [`Error::NonFiniteSolution`] if an entry of the result is NaN or infinite.
fn solve_in_place<S, F>(factor: &F, x: &mut [S]) -> Result<(), Error>
where
    S: Scalar + RealField,
    F: Solve<S>,
{
    ensure_len(factor.nrows(), x.len())?;
    factor.solve_in_place(ColMut::from_slice_mut(x));

    if x.iter().all(|entry| Scalar::is_finite(*entry)) {
        Ok(())
    } else {
        Err(Error::NonFiniteSolution)
    }
}
