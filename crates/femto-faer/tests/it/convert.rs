//! The `faer` matrices hold what the CSR views hold.

use femto_core::boundary::DofMask;
use femto_core::operator::Constrained;
use femto_faer::convert::{constrained_cols, sparse_cols, sparse_rows};
use femto_faer::faer::Col;
use femto_solve::CsrView;

use crate::support::{Assembled, apply, assert_all_close, unit_square};

/// A vector without special structure.
fn probe(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| f64::from(u32::try_from(i * 7 % 11).unwrap()) - 4.5)
        .collect()
}

/// Row and column layout both reproduce every entry, and nothing but the pattern.
#[test]
fn entries_survive_the_conversion() {
    let (nodes, cells) = unit_square(3);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let matrix = assembled.view();

    let rows = sparse_rows(&matrix);
    let cols = sparse_cols(&matrix).unwrap();

    assert_eq!((rows.nrows(), rows.ncols()), (matrix.rows(), matrix.rows()));
    assert_eq!(rows.compute_nnz(), matrix.nnz());
    assert_eq!(cols.compute_nnz(), matrix.nnz());

    for row in 0..matrix.rows() {
        for col in 0..matrix.rows() {
            assert_eq!(rows.get(row, col).copied(), matrix.get(row, col));
            assert_eq!(cols.get(row, col).copied(), matrix.get(row, col));
        }
    }
}

/// Every index type of `femto` converts, including the 16-bit one `faer` does not have.
#[test]
fn narrow_indices_and_single_precision_convert() {
    let matrix = CsrView::new(&[0_u16, 2, 3], &[0, 1, 1], &[1.5_f32, -2.0, 4.0]).unwrap();

    let rows = sparse_rows(&matrix);

    assert_eq!(rows.get(0, 1), Some(&-2.0));
    assert_eq!(rows.get(1, 0), None);
    assert_eq!(rows.get(1, 1), Some(&4.0));
}

/// The matrix with zero rows converts to an empty matrix.
#[test]
fn empty_matrix_converts() {
    let matrix = CsrView::<f64, u32>::new(&[0], &[], &[]).unwrap();

    assert_eq!(sparse_rows(&matrix).nrows(), 0);
    assert_eq!(sparse_cols(&matrix).unwrap().ncols(), 0);
}

/// The constrained matrix is the matrix of the matrix-free `Constrained` operator.
#[test]
fn constrained_matrix_matches_the_constrained_operator() {
    let (nodes, cells) = unit_square(4);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let matrix = assembled.view();
    let flags: Vec<bool> = nodes.iter().map(|node| node[0] < 0.3).collect();
    let mask = DofMask::new(&flags);
    let x = probe(matrix.rows());

    let explicit = constrained_cols(&matrix, mask).unwrap();
    let product = &explicit * &Col::from_fn(x.len(), |i| x[i]);
    let expected = apply(&Constrained::new(&matrix, mask).unwrap(), &x);

    let product: Vec<f64> = (0..x.len()).map(|i| product[i]).collect();
    assert_all_close(&product, &expected, 1e-12);
}

/// A constrained row keeps nothing but its unit diagonal, also when the pattern has no
/// diagonal entry there.
#[test]
fn constrained_rows_become_identity_rows() {
    // [ 0 3 ]
    // [ 3 5 ]
    let matrix = CsrView::new(&[0_u32, 1, 3], &[1, 0, 1], &[3.0_f64, 3.0, 5.0]).unwrap();

    let explicit = constrained_cols(&matrix, DofMask::new(&[true, false])).unwrap();

    assert_eq!(explicit.get(0, 0), Some(&1.0));
    assert_eq!(explicit.get(0, 1), None);
    assert_eq!(explicit.get(1, 0), None);
    assert_eq!(explicit.get(1, 1), Some(&5.0));
}
