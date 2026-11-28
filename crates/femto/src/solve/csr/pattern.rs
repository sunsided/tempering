//! The sparsity pattern of a finite element matrix, built in caller-provided buffers.

use crate::{Error, Index, ensure_len};
use tempering_core::ensure_capacity;

/// Returns how many column indices [`build_pattern`] needs as working storage for `cells`
/// cells with `N` nodes and `components` degrees of freedom per node:
/// `cells * (N * components)^2`.
///
/// This is an upper bound on the number of entries of the matrix. Entries shared between
/// neighboring cells are merged, so the finished pattern is usually much smaller.
#[must_use]
pub const fn pattern_capacity<const N: usize>(cells: usize, components: usize) -> usize {
    let local = N * components;

    cells.saturating_mul(local).saturating_mul(local)
}

/// Builds the CSR pattern of a matrix that couples all degrees of freedom of each cell.
///
/// `cells` is the connectivity, `nodes` the number of nodes and `components` the number of
/// degrees of freedom per node: `1` for a scalar field, the space dimension for
/// displacements. Degrees of freedom are numbered `node * components + component`.
///
/// On success `row_offsets` holds the row offsets, the first `nnz` entries of `col_indices`
/// hold the column indices, sorted within each row, and `nnz` is returned. Pass
/// `&col_indices[..nnz]` on to [`CsrMut`](crate::solve::CsrMut).
///
/// The cost is `O(cells * local^2 * log(row length))` and no memory is allocated: the
/// duplicates are sorted and merged in place.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] if `row_offsets` does not have `nodes * components + 1`
///   entries.
/// - An [`Error::Core`] workspace error if `col_indices` has fewer than
///   [`pattern_capacity`] entries.
/// - [`Error::InvalidStructure`] if a cell refers to a node that does not exist, if the
///   index type `I` cannot represent the working capacity, or if `nodes * components + 1`
///   overflows `usize`.
pub fn build_pattern<I: Index, const N: usize>(
    cells: &[[I; N]],
    nodes: usize,
    components: usize,
    row_offsets: &mut [I],
    col_indices: &mut [I],
) -> Result<usize, Error> {
    let offsets = nodes
        .checked_mul(components)
        .and_then(|rows| rows.checked_add(1))
        .ok_or(Error::InvalidStructure)?;
    let rows = offsets - 1;
    let capacity = pattern_capacity::<N>(cells.len(), components);
    ensure_len(offsets, row_offsets.len())?;
    ensure_capacity(capacity, col_indices.len())?;

    if I::from_usize(capacity.max(rows)).is_none() || !nodes_in_range(cells, nodes) {
        return Err(Error::InvalidStructure);
    }

    count_row_lengths(cells, components, row_offsets);
    accumulate_offsets(row_offsets);
    fill_columns(cells, components, row_offsets, col_indices);
    restore_offsets(row_offsets);

    Ok(merge_duplicates(row_offsets, col_indices))
}

/// Returns `true` if every node index in `cells` is smaller than `nodes`.
fn nodes_in_range<I: Index, const N: usize>(cells: &[[I; N]], nodes: usize) -> bool {
    cells.iter().flatten().all(|node| node.to_usize() < nodes)
}

/// Converts a value that is known to fit, because the capacity was checked up front.
fn index<I: Index>(value: usize) -> I {
    I::from_usize(value).expect("the pattern capacity was checked to fit the index type")
}

/// Calls `visit` with every degree of freedom of a cell.
fn for_each_dof<I: Index, const N: usize>(
    cell: &[I; N],
    components: usize,
    mut visit: impl FnMut(usize),
) {
    for node in cell {
        for component in 0..components {
            visit(node.to_usize() * components + component);
        }
    }
}

/// Step 1: stores in `row_offsets[row + 1]` how many entries, duplicates included, the
/// cells contribute to each row.
fn count_row_lengths<I: Index, const N: usize>(
    cells: &[[I; N]],
    components: usize,
    row_offsets: &mut [I],
) {
    let local = N * components;
    row_offsets.fill(index(0));

    for cell in cells {
        for_each_dof(cell, components, |row| {
            row_offsets[row + 1] = index(row_offsets[row + 1].to_usize() + local);
        });
    }
}

/// Step 2: turns the lengths into offsets by a running sum.
fn accumulate_offsets<I: Index>(row_offsets: &mut [I]) {
    let mut total = 0;

    for offset in row_offsets.iter_mut() {
        total += offset.to_usize();
        *offset = index(total);
    }
}

/// Step 3: writes the column of every contribution, using `row_offsets[row]` as the write
/// cursor of its row. Afterwards each offset points at the end of its row.
fn fill_columns<I: Index, const N: usize>(
    cells: &[[I; N]],
    components: usize,
    row_offsets: &mut [I],
    col_indices: &mut [I],
) {
    for cell in cells {
        for_each_dof(cell, components, |row| {
            for_each_dof(cell, components, |col| {
                let cursor = row_offsets[row].to_usize();

                col_indices[cursor] = index(col);
                row_offsets[row] = index(cursor + 1);
            });
        });
    }
}

/// Step 4: shifts the cursors back by one row so that they are start offsets again.
fn restore_offsets<I: Index>(row_offsets: &mut [I]) {
    let rows = row_offsets.len() - 1;

    row_offsets.copy_within(0..rows, 1);
    row_offsets[0] = index(0);
}

/// Step 5: sorts every row, drops duplicate columns, closes the gaps and rewrites the
/// offsets. Returns the number of entries that remain.
fn merge_duplicates<I: Index>(row_offsets: &mut [I], col_indices: &mut [I]) -> usize {
    let rows = row_offsets.len() - 1;
    let mut write = 0;

    for row in 0..rows {
        let (start, end) = (row_offsets[row].to_usize(), row_offsets[row + 1].to_usize());
        col_indices[start..end].sort_unstable();
        row_offsets[row] = index(write);

        for read in start..end {
            if read == start || col_indices[read] != col_indices[read - 1] {
                col_indices[write] = col_indices[read];
                write += 1;
            }
        }
    }

    row_offsets[rows] = index(write);

    write
}

#[cfg(test)]
mod tests {
    extern crate std;

    use crate::Error;

    use super::{build_pattern, pattern_capacity};
    use crate::solve::CsrView;

    /// Two triangles sharing the edge between nodes 0 and 2.
    const CELLS: [[u16; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

    /// The pattern of two triangles: nodes 1 and 3 are not coupled.
    #[test]
    fn scalar_pattern_of_two_triangles() {
        let mut offsets = [0_u16; 5];
        let mut columns = [0_u16; 18];

        let nnz = build_pattern(&CELLS, 4, 1, &mut offsets, &mut columns).unwrap();

        assert_eq!(pattern_capacity::<3>(2, 1), 18);
        assert_eq!(nnz, 14);
        assert_eq!(offsets, [0, 4, 7, 11, 14]);
        assert_eq!(columns[..nnz], [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 0, 2, 3]);
        assert!(CsrView::new(&offsets, &columns[..nnz], &[0.0_f32; 14]).is_ok());
    }

    /// With two components per node every scalar entry becomes a 2 x 2 block.
    #[test]
    fn vector_pattern_has_dense_blocks() {
        let mut offsets = [0_u32; 9];
        let mut columns = [0_u32; 72];
        let cells = CELLS.map(|cell| cell.map(u32::from));

        let nnz = build_pattern(&cells, 4, 2, &mut offsets, &mut columns).unwrap();

        assert_eq!(nnz, 56);
        assert_eq!(offsets, [0, 8, 16, 22, 28, 36, 44, 50, 56]);
        assert_eq!(columns[16..22], [0, 1, 2, 3, 4, 5]);
    }

    /// A node that belongs to no cell gets an empty row.
    #[test]
    fn isolated_nodes_get_empty_rows() {
        let mut offsets = [9_u16; 6];
        let mut columns = [0_u16; 18];

        let nnz = build_pattern(&CELLS, 5, 1, &mut offsets, &mut columns).unwrap();

        assert_eq!(nnz, 14);
        assert_eq!(offsets[4..], [14, 14]);
    }

    /// Buffers of the wrong size, bad node indices and an index type that is too narrow
    /// are all reported.
    #[test]
    fn invalid_inputs_are_reported() {
        let mut offsets = [0_u16; 5];
        let mut columns = [0_u16; 18];
        let many_cells = std::vec![[0_u16, 1, 2]; 8000];
        let mut big_columns = std::vec![0_u16; 72_000];

        assert!(matches!(
            build_pattern(&CELLS, 4, 1, &mut offsets[..4], &mut columns),
            Err(Error::DimensionMismatch {
                expected: 5,
                provided: 4
            })
        ));
        assert!(matches!(
            build_pattern(&CELLS, 4, 1, &mut offsets, &mut columns[..17]),
            Err(Error::Core(tempering_core::Error::WorkspaceTooSmall {
                required: 18,
                provided: 17
            }))
        ));
        assert_eq!(
            build_pattern(&[[0_u16, 1, 4]], 4, 1, &mut offsets, &mut columns),
            Err(Error::InvalidStructure)
        );
        assert_eq!(
            build_pattern(&many_cells, 4, 1, &mut offsets, &mut big_columns),
            Err(Error::InvalidStructure)
        );
    }

    /// A number of rows that does not fit `usize` is an error, not a panic.
    #[test]
    fn overflowing_dimensions_are_rejected() {
        let mut offsets = [0_u16; 1];
        let mut columns = [0_u16; 64];

        for (nodes, components) in [(usize::MAX, 2), (usize::MAX, 1)] {
            assert_eq!(
                build_pattern(&CELLS, nodes, components, &mut offsets, &mut columns),
                Err(Error::InvalidStructure)
            );
        }
    }
}
