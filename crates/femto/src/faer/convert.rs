//! Assembled `femto::solve` matrices as `faer` sparse matrices.
//!
//! Every function copies: `faer` owns its matrices and indexes them with `usize`, whatever
//! index type the [`CsrView`] uses. The copy is linear in the number of entries and
//! negligible next to a factorization.

use crate::boundary::DofMask;
use crate::solve::CsrView;
use crate::{Index, Scalar, ensure_len};
use alloc::vec::Vec;
use faer::sparse::{SparseColMat, SparseRowMat, SymbolicSparseRowMat, Triplet};
use faer::traits::RealField;

use crate::faer::Error;

/// Copies `matrix` into a `faer` matrix in the same compressed sparse row layout.
///
/// # Examples
///
/// ```
/// use femto::faer::convert::sparse_rows;
/// use femto::solve::CsrView;
///
/// let matrix = CsrView::new(&[0_u16, 1, 3], &[0, 0, 1], &[2.0_f32, -1.0, 4.0])?;
/// let rows = sparse_rows(&matrix);
///
/// assert_eq!(rows.get(1, 0), Some(&-1.0));
/// assert_eq!(rows.get(0, 1), None);
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[must_use]
pub fn sparse_rows<S, I>(matrix: &CsrView<'_, S, I>) -> SparseRowMat<usize, S>
where
    S: Scalar + RealField,
    I: Index,
{
    let rows = matrix.rows();
    let mut row_offsets = Vec::with_capacity(rows + 1);
    let mut col_indices = Vec::with_capacity(matrix.nnz());
    let mut values = Vec::with_capacity(matrix.nnz());

    row_offsets.push(0);

    for row in 0..rows {
        let (columns, entries) = matrix.row(row);

        col_indices.extend(columns.iter().map(|column| column.to_usize()));
        values.extend_from_slice(entries);
        row_offsets.push(col_indices.len());
    }

    // A `CsrView` has validated exactly what `new_checked` asserts: monotone offsets and
    // sorted, in-range columns. Slice lengths never exceed `isize::MAX`.
    let symbolic = SymbolicSparseRowMat::new_checked(rows, rows, row_offsets, None, col_indices);

    SparseRowMat::new(symbolic, values)
}

/// Copies `matrix` into a `faer` matrix in compressed sparse column layout, the layout its
/// factorizations work on.
///
/// # Errors
///
/// Returns [`Error::OutOfMemory`] if `faer` cannot allocate the result.
pub fn sparse_cols<S, I>(matrix: &CsrView<'_, S, I>) -> Result<SparseColMat<usize, S>, Error>
where
    S: Scalar + RealField,
    I: Index,
{
    Ok(sparse_rows(matrix).to_col_major()?)
}

/// Builds the matrix of the constrained operator `P A P + (I - P)`, with `A` the assembled
/// `matrix` and `P` the projection onto the free degrees of freedom of `mask`.
///
/// Rows and columns of constrained degrees of freedom are dropped and replaced by a one on
/// the diagonal, which keeps a symmetric matrix symmetric and a positive definite one
/// positive definite. This is the matrix the matrix-free
/// [`Constrained`](crate::operator::Constrained) operator applies; prepare the
/// right-hand side with its
/// [`constrain_rhs`](crate::operator::Constrained::constrain_rhs).
///
/// # Errors
///
/// Returns [`Error::Fem`] with a dimension mismatch if the mask does not cover one flag per
/// row, and [`Error::OutOfMemory`] if `faer` cannot allocate the result.
pub fn constrained_cols<S, I>(
    matrix: &CsrView<'_, S, I>,
    mask: DofMask<'_>,
) -> Result<SparseColMat<usize, S>, Error>
where
    S: Scalar + RealField,
    I: Index,
{
    let rows = matrix.rows();
    ensure_len(rows, mask.len())?;

    let mut triplets = Vec::with_capacity(matrix.nnz());

    for row in 0..rows {
        if mask.is_constrained(row) {
            triplets.push(Triplet::new(row, row, S::ONE));
        } else {
            push_free_entries(matrix, mask, row, &mut triplets);
        }
    }

    Ok(SparseColMat::try_new_from_triplets(rows, rows, &triplets)?)
}

/// Appends the entries of the free row `row` whose column is free as well.
fn push_free_entries<S, I>(
    matrix: &CsrView<'_, S, I>,
    mask: DofMask<'_>,
    row: usize,
    triplets: &mut Vec<Triplet<usize, usize, S>>,
) where
    S: Scalar,
    I: Index,
{
    let (columns, entries) = matrix.row(row);
    let free = columns
        .iter()
        .map(|column| column.to_usize())
        .zip(entries)
        .filter(|&(column, _)| !mask.is_constrained(column))
        .map(|(column, &value)| Triplet::new(row, column, value));

    triplets.extend(free);
}
