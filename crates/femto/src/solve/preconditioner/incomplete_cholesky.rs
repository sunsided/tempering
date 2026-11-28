//! Incomplete Cholesky factorization without fill-in, IC(0).

use crate::boundary::DofMask;
use crate::{Error, Index, Scalar, ensure_len};

use super::Preconditioner;
use crate::solve::CsrView;

/// The IC(0) preconditioner: `L L^T ~ A`, with `L` restricted to the lower triangle of the
/// sparsity pattern of `A`.
///
/// Applying it costs one forward and one backward substitution, about two sparse
/// matrix-vector products. On elliptic problems it cuts the conjugate gradient iterations
/// of [`Jacobi`](super::Jacobi) by a third or more (19 against 30 on the Laplacian of a
/// 16 x 16 triangulated square), although, like Jacobi, it does not change how they grow
/// with refinement. On a tridiagonal matrix it is the exact Cholesky factor.
///
/// The factor is stored in caller memory with one value per stored entry of `A`, in the
/// same positions; only the lower triangle and the diagonal are used.
///
/// # Breakdown
///
/// IC(0) of a symmetric positive definite matrix can meet a non-positive pivot. Factor with
/// a [`shift`](Self::with_options) then: the diagonal is scaled by `1 + shift` before
/// factoring (Manteuffel), and a small shift such as `1e-3` is usually enough.
///
/// # Dirichlet conditions
///
/// With a [`DofMask`], the factor is that of the
/// [`Constrained`](crate::operator::Constrained) operator: constrained rows and columns
/// become rows and columns of the identity. Use it with a `Constrained` view of the same
/// matrix.
///
/// # Examples
///
/// ```
/// use femto::solve::CsrView;
/// use femto::solve::preconditioner::{IncompleteCholesky, Preconditioner};
///
/// // A tridiagonal matrix: IC(0) is exact, so applying it solves the system.
/// let offsets = [0_u32, 2, 5, 7];
/// let columns = [0, 1, 0, 1, 2, 1, 2];
/// let values = [2.0_f64, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];
/// let matrix = CsrView::new(&offsets, &columns, &values)?;
/// let mut storage = [0.0; 7];
/// let factor = IncompleteCholesky::new(&matrix, &mut storage)?;
/// let mut x = [0.0; 3];
///
/// factor.apply(&[1.0, 0.0, 1.0], &mut x)?;
///
/// assert!(x.iter().all(|&value| (value - 1.0).abs() < 1e-14));
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[derive(Debug)]
pub struct IncompleteCholesky<'a, S, I = u32> {
    /// The pattern of the factored matrix.
    pattern: CsrView<'a, S, I>,
    /// Factor entries in the positions of the pattern. Lower triangle and diagonal are
    /// valid; the diagonal is positive and finite.
    factor: &'a [S],
}

impl<'a, S: Scalar, I: Index> IncompleteCholesky<'a, S, I> {
    /// Factors `matrix` into `storage`, without shift or mask.
    ///
    /// # Errors
    ///
    /// The same as [`with_options`](Self::with_options).
    pub fn new(matrix: &CsrView<'a, S, I>, storage: &'a mut [S]) -> Result<Self, Error> {
        Self::with_options(matrix, None, S::ZERO, storage)
    }

    /// Factors `matrix` into `storage`, treating the degrees of freedom of `mask` as
    /// constrained and scaling the diagonal by `1 + shift`.
    ///
    /// Only the lower triangle of `matrix` is read; it is assumed symmetric.
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `storage` does not have one entry per stored entry
    ///   of `matrix`, or `mask` does not have one flag per row.
    /// - [`Error::InvalidStructure`] if a row has no diagonal entry.
    /// - [`Error::NotPositiveDefinite`] if a pivot is not positive and finite; retry with a
    ///   larger `shift`.
    /// - [`tempering_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if `shift`
    ///   is negative or not finite.
    pub fn with_options(
        matrix: &CsrView<'a, S, I>,
        mask: Option<&DofMask<'_>>,
        shift: S,
        storage: &'a mut [S],
    ) -> Result<Self, Error> {
        ensure_len(matrix.nnz(), storage.len())?;

        if !(shift.is_finite() && shift >= S::ZERO) {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        if let Some(mask) = mask {
            ensure_len(matrix.rows(), mask.flags().len())?;
        }

        copy_masked(matrix, mask, S::ONE + shift, storage)?;

        for row in 0..matrix.rows() {
            factor_row(matrix, row, storage)?;
        }

        Ok(Self {
            pattern: *matrix,
            factor: storage,
        })
    }

    /// Reuses a factor computed earlier into `factor`, for example one read back from a
    /// checkpoint, without factoring again.
    ///
    /// `factor` must have been written by [`new`](Self::new) or
    /// [`with_options`](Self::with_options) for a matrix with the pattern of `pattern`;
    /// only its diagonal is checked. The values of `pattern` are not read.
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `factor` does not have one entry per stored entry
    ///   of `pattern`.
    /// - [`Error::InvalidStructure`] if a row has no diagonal entry.
    /// - [`Error::NotPositiveDefinite`] if a diagonal entry of the factor is not positive
    ///   and finite.
    pub fn from_factor(pattern: &CsrView<'a, S, I>, factor: &'a [S]) -> Result<Self, Error> {
        ensure_len(pattern.nnz(), factor.len())?;

        let columns = pattern.columns();

        for row in 0..pattern.rows() {
            let position = diagonal_position(columns, pattern.range(row), row)
                .ok_or(Error::InvalidStructure)?;
            let pivot = factor[position];

            if !(pivot > S::ZERO && pivot.is_finite()) {
                return Err(Error::NotPositiveDefinite);
            }
        }

        Ok(Self {
            pattern: *pattern,
            factor,
        })
    }

    /// The factor entries, in the positions of the pattern: what a checkpoint stores and
    /// [`from_factor`](Self::from_factor) takes back.
    #[must_use]
    pub const fn factor(&self) -> &'a [S] {
        self.factor
    }

    /// Number of rows of the factored matrix.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.pattern.rows()
    }

    /// Solves `L y = b` in place, row by row from the top.
    fn forward(&self, x: &mut [S]) {
        let columns = self.pattern.columns();

        for row in 0..self.dim() {
            let range = self.pattern.range(row);
            let mut sum = x[row];
            let mut pivot = S::ONE;

            for position in range {
                let column = columns[position].to_usize();

                if column < row {
                    sum -= self.factor[position] * x[column];
                } else if column == row {
                    pivot = self.factor[position];
                }
            }

            x[row] = sum / pivot;
        }
    }

    /// Solves `L^T x = y` in place, scattering each finished entry into the rows above.
    fn backward(&self, x: &mut [S]) {
        let columns = self.pattern.columns();

        for row in (0..self.dim()).rev() {
            let range = self.pattern.range(row);
            let pivot = diagonal_position(columns, range.clone(), row)
                .map_or(S::ONE, |position| self.factor[position]);

            x[row] /= pivot;

            let value = x[row];

            for position in range {
                let column = columns[position].to_usize();

                if column < row {
                    x[column] -= self.factor[position] * value;
                }
            }
        }
    }
}

impl<S: Scalar, I: Index> Preconditioner<S> for IncompleteCholesky<'_, S, I> {
    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), residual.len())?;
        ensure_len(self.dim(), out.len())?;

        out.copy_from_slice(residual);
        self.forward(out);
        self.backward(out);

        Ok(())
    }
}

/// Copies the matrix values into `storage`, replacing the rows and columns of constrained
/// degrees of freedom by those of the identity and scaling the diagonal by `diagonal_scale`.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if a row has no diagonal entry.
fn copy_masked<S: Scalar, I: Index>(
    matrix: &CsrView<'_, S, I>,
    mask: Option<&DofMask<'_>>,
    diagonal_scale: S,
    storage: &mut [S],
) -> Result<(), Error> {
    let constrained = |index: usize| mask.is_some_and(|mask| mask.is_constrained(index));
    let columns = matrix.columns();

    for row in 0..matrix.rows() {
        let range = matrix.range(row);
        let (_, values) = matrix.row(row);

        diagonal_position(columns, range.clone(), row).ok_or(Error::InvalidStructure)?;

        for (position, &value) in range.zip(values) {
            let column = columns[position].to_usize();

            storage[position] = if column == row {
                if constrained(row) {
                    S::ONE
                } else {
                    value * diagonal_scale
                }
            } else if constrained(row) || constrained(column) {
                S::ZERO
            } else {
                value
            };
        }
    }

    Ok(())
}

/// Computes row `row` of the factor in place, assuming all rows above are final.
///
/// `L_ij = (A_ij - sum_{k < j} L_ik L_jk) / L_jj` for each stored `j < i`, then
/// `L_ii = sqrt(A_ii - sum_{k < i} L_ik^2)`.
///
/// # Errors
///
/// Returns [`Error::NotPositiveDefinite`] if the pivot is not positive and finite.
fn factor_row<S: Scalar, I: Index>(
    pattern: &CsrView<'_, S, I>,
    row: usize,
    factor: &mut [S],
) -> Result<(), Error> {
    let columns = pattern.columns();
    let range = pattern.range(row);

    for position in range.clone() {
        let column = columns[position].to_usize();

        if column > row {
            break;
        }

        let overlap = sparse_dot(
            pattern,
            factor,
            range.clone(),
            pattern.range(column),
            column,
        );

        if column < row {
            let pivot_position = diagonal_position(columns, pattern.range(column), column)
                .ok_or(Error::InvalidStructure)?;

            factor[position] = (factor[position] - overlap) / factor[pivot_position];
        } else {
            let diagonal = factor[position] - overlap;

            if !(diagonal > S::ZERO && diagonal.is_finite()) {
                return Err(Error::NotPositiveDefinite);
            }

            factor[position] = diagonal.sqrt();
        }
    }

    Ok(())
}

/// Returns `sum_k L[first, k] * L[second, k]` over the columns `k < limit` both rows store.
fn sparse_dot<S: Scalar, I: Index>(
    pattern: &CsrView<'_, S, I>,
    factor: &[S],
    first: core::ops::Range<usize>,
    second: core::ops::Range<usize>,
    limit: usize,
) -> S {
    let columns = pattern.columns();
    let (mut a, mut b) = (first.start, second.start);
    let mut sum = S::ZERO;

    while a < first.end && b < second.end {
        let (left, right) = (columns[a].to_usize(), columns[b].to_usize());

        if left >= limit || right >= limit {
            break;
        }

        match left.cmp(&right) {
            core::cmp::Ordering::Less => a += 1,
            core::cmp::Ordering::Greater => b += 1,
            core::cmp::Ordering::Equal => {
                sum += factor[a] * factor[b];
                a += 1;
                b += 1;
            }
        }
    }

    sum
}

/// Returns the position of the diagonal entry of `row` within `range`, if it is stored.
fn diagonal_position<I: Index>(
    columns: &[I],
    range: core::ops::Range<usize>,
    row: usize,
) -> Option<usize> {
    let start = range.start;

    columns[range]
        .binary_search_by(|column| column.to_usize().cmp(&row))
        .ok()
        .map(|offset| start + offset)
}

#[cfg(test)]
mod tests;
