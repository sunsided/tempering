//! Assembled sparse matrices as dense `nalgebra` matrices.
//!
//! A dense copy of a finite element matrix is quadratic in the number of degrees of
//! freedom. It is meant for small systems: reference solves in tests, eigenvalues and
//! condition numbers while debugging a formulation. For production-sized sparse direct
//! solves use the `faer` module (feature `faer`).

use crate::solve::CsrView;
use crate::{Index, Scalar};
use nalgebra::DMatrix;

/// Copies an assembled matrix into a dense one. Entries outside the pattern are zero.
///
/// # Examples
///
/// ```
/// use femto::nalgebra::dense::dense;
/// use femto::solve::CsrView;
/// use nalgebra::DVector;
///
/// // [ 4 1 ]       [ 1 ]
/// // [ 1 3 ] x  =  [ 2 ]
/// let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[4.0_f64, 1.0, 1.0, 3.0])?;
/// let x = dense(&matrix)
///     .cholesky()
///     .expect("the matrix is positive definite")
///     .solve(&DVector::from_vec(vec![1.0, 2.0]));
///
/// assert!((x[0] - 1.0 / 11.0).abs() < 1e-14);
/// assert!((x[1] - 7.0 / 11.0).abs() < 1e-14);
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[must_use]
pub fn dense<S, I>(matrix: &CsrView<'_, S, I>) -> DMatrix<S>
where
    S: Scalar + nalgebra::Scalar,
    I: Index,
{
    let dim = matrix.rows();
    let mut dense = DMatrix::from_element(dim, dim, S::ZERO);

    for row in 0..dim {
        let (columns, values) = matrix.row(row);

        for (column, &value) in columns.iter().zip(values) {
            dense[(row, column.to_usize())] = value;
        }
    }

    dense
}
