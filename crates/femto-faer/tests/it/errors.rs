//! Matrices and vectors the direct solvers must refuse.

use femto_core::boundary::DofMask;
use femto_faer::convert::constrained_cols;
use femto_faer::{Cholesky, Error, Lu};
use femto_solve::CsrView;

use crate::support::{Assembled, unit_square};

/// An indefinite matrix is refused by Cholesky and solved by LU.
#[test]
fn cholesky_refuses_an_indefinite_matrix() {
    // [ 1  2 ]
    // [ 2  1 ]
    let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[1.0_f64, 2.0, 2.0, 1.0]).unwrap();
    let mut x = [3.0, 3.0];

    Lu::new(&matrix).unwrap().solve_in_place(&mut x).unwrap();

    assert!(matches!(
        Cholesky::new(&matrix),
        Err(Error::NotPositiveDefinite { .. })
    ));
    assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
}

/// The stiffness matrix of a body without any Dirichlet condition is singular: Cholesky
/// either stops at the zero pivot or produces a solution that is not finite or absurdly
/// large, and never a plausible one.
#[test]
fn unconstrained_stiffness_is_not_solved_silently() {
    let (nodes, cells) = unit_square(2);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let mut x = vec![1.0; nodes.len()];

    let outcome = Cholesky::new(&assembled.view()).and_then(|factor| factor.solve_in_place(&mut x));

    assert!(outcome.is_err() || x.iter().any(|entry| entry.abs() > 1e10));
}

/// A matrix with an empty row is structurally singular.
#[test]
fn lu_reports_a_structurally_singular_matrix() {
    let matrix = CsrView::new(&[0_u32, 1, 1], &[0], &[1.0_f64]).unwrap();

    assert!(matches!(
        Lu::new(&matrix),
        Err(Error::StructurallySingular { .. })
    ));
}

/// A numerically singular matrix shows up as a non-finite solution of the LU solve.
#[test]
fn lu_reports_a_numerically_singular_matrix() {
    // [ 1 1 ]
    // [ 1 1 ]
    let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[1.0_f64; 4]).unwrap();
    let mut x = [1.0, 2.0];

    let outcome = Lu::new(&matrix).and_then(|factor| factor.solve_in_place(&mut x));

    assert_eq!(outcome, Err(Error::NonFiniteSolution));
}

/// Vectors and masks of the wrong length are errors, not panics.
#[test]
fn dimension_mismatches_are_reported() {
    let matrix = CsrView::new(&[0_u32, 1, 2], &[0, 1], &[2.0_f64, 2.0]).unwrap();
    let mismatch = Error::Fem(femto_core::Error::DimensionMismatch {
        expected: 2,
        provided: 3,
    });
    let mask = DofMask::new(&[false; 3]);

    assert_eq!(
        Cholesky::new(&matrix)
            .unwrap()
            .solve_in_place(&mut [0.0; 3]),
        Err(mismatch)
    );
    assert_eq!(
        Lu::new(&matrix).unwrap().solve_in_place(&mut [0.0; 3]),
        Err(mismatch)
    );
    assert_eq!(constrained_cols(&matrix, mask).err(), Some(mismatch));
    assert_eq!(Cholesky::constrained(&matrix, mask).err(), Some(mismatch));
}

/// A non-finite right-hand side is reported instead of being returned as a solution.
#[test]
fn non_finite_right_hand_side_is_reported() {
    let matrix = CsrView::new(&[0_u32, 1, 2], &[0, 1], &[2.0_f64, 2.0]).unwrap();

    assert_eq!(
        Cholesky::new(&matrix)
            .unwrap()
            .solve_in_place(&mut [1.0, f64::NAN]),
        Err(Error::NonFiniteSolution)
    );
}
