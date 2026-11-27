//! Assembled and matrix-free solves of the same problem give the same answer.

use fem_validation::Path;
use fem_validation::{cantilever, heat};

/// Returns the largest absolute difference between two vectors.
fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}

/// Heat problem: the two solutions agree far below the discretization error.
#[test]
fn heat_solutions_agree() {
    let (_, assembled) = heat::solve(24, Path::Assembled).unwrap();
    let (_, matrix_free) = heat::solve(24, Path::MatrixFree).unwrap();

    assert!(max_difference(&assembled.values, &matrix_free.values) < 1e-11);
}

/// Cantilever: the two displacement fields agree to the solver tolerance.
#[test]
fn cantilever_solutions_agree() {
    let beam = cantilever::Beam::SLENDER;
    let (_, assembled) = cantilever::solve(&beam, 4, Path::Assembled).unwrap();
    let (_, matrix_free) = cantilever::solve(&beam, 4, Path::MatrixFree).unwrap();

    assert!(max_difference(&assembled.values, &matrix_free.values) < 1e-7);
    assert_eq!(assembled.values.len(), 330);
}
