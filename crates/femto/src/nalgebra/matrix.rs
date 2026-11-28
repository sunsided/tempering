//! Row-major nested arrays and `nalgebra` matrices.

use nalgebra::{SMatrix, Scalar};

/// Converts a nested array, stored row by row, into a matrix.
///
/// This is the layout of scalar element matrices (`[[S; N]; N]`) and of the tensors of
/// `femto`: strains, stresses and deformation gradients (`[[S; D]; D]`).
///
/// # Examples
///
/// ```
/// use femto::nalgebra::matrix;
///
/// let m = matrix(&[[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
///
/// assert_eq!(m.shape(), (2, 3));
/// assert_eq!(m[(1, 0)], 4.0);
/// ```
#[must_use]
pub fn matrix<S, const R: usize, const C: usize>(rows: &[[S; C]; R]) -> SMatrix<S, R, C>
where
    S: Scalar + Copy,
{
    SMatrix::from_fn(|row, col| rows[row][col])
}

/// Converts a matrix into a nested array, stored row by row. The inverse of [`matrix`].
///
/// # Examples
///
/// ```
/// use femto::nalgebra::rows;
/// use nalgebra::Matrix2;
///
/// assert_eq!(rows(&Matrix2::new(1, 2, 3, 4)), [[1, 2], [3, 4]]);
/// ```
#[must_use]
pub fn rows<S, const R: usize, const C: usize>(matrix: &SMatrix<S, R, C>) -> [[S; C]; R]
where
    S: Scalar + Copy,
{
    core::array::from_fn(|row| core::array::from_fn(|col| matrix[(row, col)]))
}
