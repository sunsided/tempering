//! A minimal compressed sparse row matrix over borrowed storage.
//!
//! The matrix is square and its storage is three caller-owned slices:
//!
//! - `row_offsets`, one more entry than rows: row `r` occupies the entries
//!   `row_offsets[r]..row_offsets[r + 1]`.
//! - `col_indices`, the column of every entry, strictly increasing within a row.
//! - `values`, the entries themselves.
//!
//! [`CsrView`] reads such a matrix and is a [`LinearOperator`]. [`CsrMut`] additionally
//! writes values into a fixed pattern, which is how [`assembly`](crate::solve::assembly) fills it.
//! [`build_pattern`] derives the pattern from mesh connectivity.

mod pattern;

pub use pattern::{build_pattern, pattern_capacity};

use crate::operator::LinearOperator;
use crate::{Error, Index, Scalar, ensure_len};

use crate::solve::Diagonal;

/// Checks the structural invariants of a CSR matrix and returns its number of rows.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if `row_offsets` is empty, does not start at zero,
/// decreases, or does not end at `col_indices.len()`; if a column index is not smaller
/// than the number of rows; or if the columns of a row are not strictly increasing.
/// Returns [`Error::DimensionMismatch`] if there are not as many values as column indices.
fn validate<I: Index>(row_offsets: &[I], col_indices: &[I], values: usize) -> Result<usize, Error> {
    ensure_len(col_indices.len(), values)?;

    let Some(rows) = row_offsets.len().checked_sub(1) else {
        return Err(Error::InvalidStructure);
    };
    let bounds_ok =
        row_offsets[0].to_usize() == 0 && row_offsets[rows].to_usize() == col_indices.len();
    let rows_ok = row_offsets.windows(2).all(|pair| {
        let (start, end) = (pair[0].to_usize(), pair[1].to_usize());

        start <= end && end <= col_indices.len() && is_sorted_row(&col_indices[start..end], rows)
    });

    if bounds_ok && rows_ok {
        Ok(rows)
    } else {
        Err(Error::InvalidStructure)
    }
}

/// Returns `true` if the column indices of one row are strictly increasing and smaller
/// than `rows`.
fn is_sorted_row<I: Index>(columns: &[I], rows: usize) -> bool {
    columns.windows(2).all(|pair| pair[0] < pair[1])
        && columns.last().is_none_or(|last| last.to_usize() < rows)
}

/// Returns the range of entries that row `row` occupies.
fn row_range<I: Index>(row_offsets: &[I], row: usize) -> core::ops::Range<usize> {
    row_offsets[row].to_usize()..row_offsets[row + 1].to_usize()
}

/// A read-only square sparse matrix in compressed sparse row form.
///
/// See the [module documentation](self) for the layout.
///
/// # Examples
///
/// ```
/// use femto::solve::{CsrView, LinearOperator};
///
/// // [ 2 -1  0 ]
/// // [-1  2 -1 ]
/// // [ 0 -1  2 ]
/// let matrix = CsrView::new(
///     &[0_u16, 2, 5, 7],
///     &[0, 1, 0, 1, 2, 1, 2],
///     &[2.0_f32, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
/// )?;
/// let mut product = [0.0; 3];
///
/// matrix.apply(&[1.0, 2.0, 3.0], &mut product, &mut [])?;
///
/// assert_eq!(product, [0.0, 0.0, 4.0]);
/// assert_eq!(matrix.get(0, 2), None);
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[derive(Debug, PartialEq)]
pub struct CsrView<'a, S, I = u32> {
    /// Start of every row in `col_indices` and `values`, plus the total entry count.
    row_offsets: &'a [I],
    /// Column of every stored entry.
    col_indices: &'a [I],
    /// Every stored entry.
    values: &'a [S],
}

impl<S, I> Clone for CsrView<'_, S, I> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, I> Copy for CsrView<'_, S, I> {}

impl<'a, S: Scalar, I: Index> CsrView<'a, S, I> {
    /// Wraps borrowed CSR storage after validating its structure.
    ///
    /// The check is linear in the number of entries.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] if the offsets or column indices violate the
    /// layout described in the [module documentation](self), and
    /// [`Error::DimensionMismatch`] if `values` and `col_indices` differ in length.
    pub fn new(row_offsets: &'a [I], col_indices: &'a [I], values: &'a [S]) -> Result<Self, Error> {
        validate(row_offsets, col_indices, values.len())?;

        Ok(Self {
            row_offsets,
            col_indices,
            values,
        })
    }

    /// Number of rows, which equals the number of columns.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    /// Number of stored entries.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the positions in the value array that row `row` occupies.
    ///
    /// # Panics
    ///
    /// Panics if `row` is not smaller than [`rows`](Self::rows).
    pub(crate) fn range(&self, row: usize) -> core::ops::Range<usize> {
        row_range(self.row_offsets, row)
    }

    /// The column index of every stored entry, row after row.
    pub(crate) const fn columns(&self) -> &'a [I] {
        self.col_indices
    }

    /// Returns the column indices and values of one row.
    ///
    /// # Panics
    ///
    /// Panics if `row` is not smaller than [`rows`](Self::rows).
    #[must_use]
    pub fn row(&self, row: usize) -> (&'a [I], &'a [S]) {
        let range = row_range(self.row_offsets, row);

        (&self.col_indices[range.clone()], &self.values[range])
    }

    /// Returns the stored entry at `(row, col)`, or `None` if it is not part of the pattern
    /// or out of range.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<S> {
        if row >= self.rows() {
            return None;
        }

        let (columns, values) = self.row(row);
        let position = columns
            .binary_search_by(|probe| probe.to_usize().cmp(&col))
            .ok()?;

        Some(values[position])
    }
}

impl<S: Scalar, I: Index> LinearOperator<S> for CsrView<'_, S, I> {
    fn dim(&self) -> usize {
        self.rows()
    }

    fn apply(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.rows(), x.len())?;
        ensure_len(self.rows(), out.len())?;

        for (row, entry) in out.iter_mut().enumerate() {
            let (columns, values) = self.row(row);

            *entry = columns
                .iter()
                .zip(values)
                .fold(S::ZERO, |sum, (column, &value)| {
                    sum + value * x[column.to_usize()]
                });
        }

        Ok(())
    }
}

impl<S: Scalar, I: Index> Diagonal<S> for CsrView<'_, S, I> {
    /// Entries missing from the pattern are reported as zero.
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.rows(), out.len())?;

        for (row, entry) in out.iter_mut().enumerate() {
            *entry = self.get(row, row).unwrap_or(S::ZERO);
        }

        Ok(())
    }
}

/// A square sparse matrix with a fixed pattern and writable values.
///
/// The pattern, `row_offsets` and `col_indices`, is borrowed immutably and can be shared by
/// several matrices, for example a stiffness and a mass matrix on the same mesh.
#[derive(Debug, PartialEq)]
pub struct CsrMut<'a, S, I = u32> {
    /// Start of every row in `col_indices` and `values`, plus the total entry count.
    row_offsets: &'a [I],
    /// Column of every stored entry.
    col_indices: &'a [I],
    /// Every stored entry.
    values: &'a mut [S],
}

impl<'a, S: Scalar, I: Index> CsrMut<'a, S, I> {
    /// Wraps a pattern and value storage after validating the structure.
    ///
    /// The values are left as they are; call [`clear`](Self::clear) before assembling into
    /// fresh storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] if the offsets or column indices violate the
    /// layout described in the [module documentation](self), and
    /// [`Error::DimensionMismatch`] if `values` and `col_indices` differ in length.
    pub fn new(
        row_offsets: &'a [I],
        col_indices: &'a [I],
        values: &'a mut [S],
    ) -> Result<Self, Error> {
        validate(row_offsets, col_indices, values.len())?;

        Ok(Self {
            row_offsets,
            col_indices,
            values,
        })
    }

    /// Number of rows, which equals the number of columns.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    /// Sets every stored entry to zero.
    pub fn clear(&mut self) {
        self.values.fill(S::ZERO);
    }

    /// Adds `value` to the entry at `(row, col)`.
    ///
    /// The entry is found by binary search within the row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] if `(row, col)` is out of range or not part of
    /// the pattern. Nothing is changed in that case.
    pub fn add(&mut self, row: usize, col: usize, value: S) -> Result<(), Error> {
        if row >= self.rows() {
            return Err(Error::InvalidStructure);
        }

        let range = row_range(self.row_offsets, row);
        let position = self.col_indices[range.clone()]
            .binary_search_by(|probe| probe.to_usize().cmp(&col))
            .map_err(|_| Error::InvalidStructure)?;

        self.values[range.start + position] += value;

        Ok(())
    }

    /// Returns a read-only view of the matrix.
    #[must_use]
    pub fn as_view(&self) -> CsrView<'_, S, I> {
        CsrView {
            row_offsets: self.row_offsets,
            col_indices: self.col_indices,
            values: self.values,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Error;
    use crate::operator::LinearOperator;

    use super::{CsrMut, CsrView};
    use crate::solve::Diagonal;
    use crate::solve::testing::assert_all_close;

    /// Row offsets of a 3 x 3 tridiagonal pattern.
    const OFFSETS: [u32; 4] = [0, 2, 5, 7];
    /// Column indices of a 3 x 3 tridiagonal pattern.
    const COLUMNS: [u32; 7] = [0, 1, 0, 1, 2, 1, 2];
    /// The second-difference matrix on that pattern.
    const VALUES: [f64; 7] = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

    /// Product, diagonal and entry lookup of the second-difference matrix.
    #[test]
    fn view_applies_and_reports_entries() {
        let matrix = CsrView::new(&OFFSETS, &COLUMNS, &VALUES).unwrap();
        let mut product = [0.0; 3];
        let mut diagonal = [0.0; 3];

        matrix
            .apply(&[1.0, 0.0, -1.0], &mut product, &mut [])
            .unwrap();
        matrix.diagonal(&mut diagonal).unwrap();

        assert_eq!((matrix.rows(), matrix.nnz()), (3, 7));
        assert_all_close(&product, &[2.0, 0.0, -2.0], 0.0);
        assert_all_close(&diagonal, &[2.0; 3], 0.0);
        assert_eq!(
            matrix.get(1, 2).map(f64::to_bits),
            Some((-1.0_f64).to_bits())
        );
        assert_eq!(matrix.get(0, 2), None);
        assert_eq!(matrix.get(3, 0), None);
    }

    /// Every way of breaking the layout is detected.
    #[test]
    fn invalid_structures_are_rejected() {
        let invalid = Err(Error::InvalidStructure);
        let values = [0.0_f64; 7];

        assert_eq!(CsrView::<f64, u32>::new(&[], &[], &[]), invalid);
        assert_eq!(CsrView::new(&[1_u32, 2, 5, 7], &COLUMNS, &values), invalid);
        assert_eq!(CsrView::new(&[0_u32, 2, 5, 6], &COLUMNS, &values), invalid);
        assert_eq!(CsrView::new(&[0_u32, 5, 2, 7], &COLUMNS, &values), invalid);
        assert_eq!(CsrView::new(&[0_u32, 2, 9, 7], &COLUMNS, &values), invalid);
        assert_eq!(
            CsrView::new(&OFFSETS, &[0, 1, 0, 1, 3, 1, 2], &values),
            invalid
        );
        assert_eq!(
            CsrView::new(&OFFSETS, &[1, 0, 0, 1, 2, 1, 2], &values),
            invalid
        );
        assert_eq!(
            CsrView::new(&OFFSETS, &[0, 0, 0, 1, 2, 1, 2], &values),
            invalid
        );
        assert!(matches!(
            CsrView::new(&OFFSETS, &COLUMNS, &values[..6]),
            Err(Error::DimensionMismatch {
                expected: 7,
                provided: 6
            })
        ));
    }

    /// An empty matrix with zero rows is valid.
    #[test]
    fn empty_matrix_is_valid() {
        let matrix = CsrView::<f64, u16>::new(&[0], &[], &[]).unwrap();

        assert_eq!(matrix.rows(), 0);
        assert!(matrix.apply(&[], &mut [], &mut []).is_ok());
    }

    /// Values accumulate in pattern entries, and entries outside the pattern are refused.
    #[test]
    fn add_accumulates_within_the_pattern() {
        let mut values = [7.0; 7];
        let mut matrix = CsrMut::new(&OFFSETS, &COLUMNS, &mut values).unwrap();

        matrix.clear();
        matrix.add(1, 2, 1.5).unwrap();
        matrix.add(1, 2, 2.0).unwrap();
        matrix.add(2, 2, -1.0).unwrap();

        assert_eq!(matrix.add(0, 2, 1.0), Err(Error::InvalidStructure));
        assert_eq!(matrix.add(3, 0, 1.0), Err(Error::InvalidStructure));
        assert_eq!(
            matrix.as_view().get(1, 2).map(f64::to_bits),
            Some(3.5_f64.to_bits())
        );
        assert_all_close(&values, &[0.0, 0.0, 0.0, 0.0, 3.5, 0.0, -1.0], 0.0);
    }

    /// Applying to vectors of the wrong length is an error.
    #[test]
    fn dimension_mismatch_is_reported() {
        let matrix = CsrView::new(&OFFSETS, &COLUMNS, &VALUES).unwrap();

        assert!(matrix.apply(&[0.0; 2], &mut [0.0; 3], &mut []).is_err());
        assert!(matrix.apply(&[0.0; 3], &mut [0.0; 4], &mut []).is_err());
        assert!(matrix.diagonal(&mut [0.0; 2]).is_err());
    }
}
