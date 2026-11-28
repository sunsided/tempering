//! Kani proof harnesses for buffer bounds in the sparse-matrix code.
//!
//! Compiled only by `cargo kani`, which sets `cfg(kani)`. A CSR view validates its three
//! arrays once and then indexes without checking again. The harnesses prove, for every
//! array content of a small size, that validation admits nothing that later indexes out of
//! bounds. Run with `task verify:kani`.
//!
//! The pattern builder is not proven here: it sorts its rows, and sorting symbolic data, or
//! even concrete data in buffers of symbolic length, did not finish within an hour. The
//! `pattern` fuzz target checks it instead, with a stronger property than a proof of this
//! size could state: every built pattern couples every pair of degrees of freedom that
//! share a cell.

use crate::operator::LinearOperator;

use crate::solve::csr::{CsrMut, CsrView};
use crate::solve::{Diagonal, Error};

/// Number of rows of the proven matrices.
const ROWS: usize = 3;

/// Number of stored entries the proven matrices have room for.
const ENTRIES: usize = 4;

/// Returns any row offsets, sorted or not.
fn any_offsets() -> [u16; ROWS + 1] {
    kani::any()
}

/// Returns any column indices, sorted or not, in range or not.
fn any_columns() -> [u16; ENTRIES] {
    kani::any()
}

/// Returns any number of stored entries the buffers can hold.
fn any_entry_count() -> usize {
    let entries: usize = kani::any();
    kani::assume(entries <= ENTRIES);

    entries
}

/// Validation never indexes out of bounds itself, whatever the three arrays hold and
/// however long they are.
#[kani::proof]
#[kani::unwind(6)]
fn validation_is_total() {
    let (offsets, columns) = (any_offsets(), any_columns());
    let values = [0.0_f32; ENTRIES];
    let offset_len: usize = kani::any();
    kani::assume(offset_len <= offsets.len());

    let view = CsrView::new(
        &offsets[..offset_len],
        &columns[..any_entry_count()],
        &values[..any_entry_count()],
    );

    assert!(offset_len > 0 || view.is_err());
}

/// Every matrix the view accepts can be read, row by row and entry by entry, without
/// leaving its arrays, and its columns are in range and strictly ascending.
#[kani::proof]
#[kani::unwind(6)]
fn accepted_views_are_read_in_bounds() {
    let (offsets, columns) = (any_offsets(), any_columns());
    let values = [1.0_f32; ENTRIES];
    let entries = any_entry_count();

    if let Ok(view) = CsrView::new(&offsets, &columns[..entries], &values[..entries]) {
        let (row, column): (usize, usize) = (kani::any(), kani::any());
        let _entry = view.get(row, column);

        if row < view.rows() {
            let (row_columns, row_values) = view.row(row);

            assert!(row_columns.len() == row_values.len());
            assert!(row_columns.iter().all(|&c| usize::from(c) < ROWS));
            assert!(row_columns.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }
}

/// Multiplying with an accepted matrix and extracting its diagonal read `x` and write `out`
/// inside their bounds, and report vectors of any other length.
#[kani::proof]
#[kani::unwind(6)]
fn accepted_views_apply_in_bounds() {
    let (offsets, columns) = (any_offsets(), any_columns());
    let values = [1.0_f32; ENTRIES];
    let entries = any_entry_count();
    let x = [1.0_f32; ROWS + 1];
    let mut out = [0.0_f32; ROWS + 1];
    let (x_len, out_len): (usize, usize) = (kani::any(), kani::any());
    kani::assume(x_len <= x.len() && out_len <= out.len());

    if let Ok(view) = CsrView::new(&offsets, &columns[..entries], &values[..entries]) {
        let applied = view.apply(&x[..x_len], &mut out[..out_len], &mut []);

        assert!(applied.is_ok() == (x_len == ROWS && out_len == ROWS));
        assert!(view.diagonal(&mut out[..out_len]).is_ok() == (out_len == ROWS));
    }
}

/// Adding to an accepted matrix writes inside the value array or reports the entry as
/// outside the pattern.
#[kani::proof]
#[kani::unwind(6)]
fn accepted_matrices_are_written_in_bounds() {
    let (offsets, columns) = (any_offsets(), any_columns());
    let mut values = [0.0_f32; ENTRIES];
    let entries = any_entry_count();

    if let Ok(mut matrix) = CsrMut::new(&offsets, &columns[..entries], &mut values[..entries]) {
        let (row, column): (usize, usize) = (kani::any(), kani::any());
        let stored = matrix.as_view().get(row, column).is_some();

        match matrix.add(row, column, 1.0) {
            Ok(()) => assert!(stored),
            Err(error) => assert!(!stored && error == Error::InvalidStructure),
        }
    }
}
