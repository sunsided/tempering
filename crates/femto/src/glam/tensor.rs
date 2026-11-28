//! Small tensors as `glam` matrices.

use glam::{DMat2, DMat3, Mat2, Mat3};

/// A `glam` matrix that converts to and from the row-major nested arrays `femto` uses for
/// tensors.
///
/// `glam` stores and constructs matrices column by column, `femto` indexes
/// `tensor[row][column]`. Going through this trait instead of `from_cols_array_2d` keeps the
/// transpose in one place.
///
/// # Examples
///
/// Rotating a stress tensor into another frame:
///
/// ```
/// use femto::glam::RowMajor;
/// use glam::DMat2;
///
/// let stress = [[2.0_f64, 0.5], [0.5, 1.0]];
/// let rotation = DMat2::from_angle(core::f64::consts::FRAC_PI_2);
///
/// let rotated = (rotation * DMat2::from_row_arrays(&stress) * rotation.transpose()).to_row_arrays();
///
/// // A quarter turn swaps the normal stresses and flips the shear.
/// assert!((rotated[0][0] - 1.0).abs() < 1e-15);
/// assert!((rotated[1][1] - 2.0).abs() < 1e-15);
/// assert!((rotated[0][1] + 0.5).abs() < 1e-15);
/// ```
pub trait RowMajor: Sized {
    /// The nested array, one inner array per row.
    type Rows;

    /// Builds the matrix whose entry `(row, column)` is `rows[row][column]`.
    #[must_use]
    fn from_row_arrays(rows: &Self::Rows) -> Self;

    /// Returns the entries row by row: `result[row][column]`.
    #[must_use]
    fn to_row_arrays(&self) -> Self::Rows;
}

/// Implements [`RowMajor`] by transposing the column-major array conversions of `glam`.
macro_rules! impl_row_major {
    ($($matrix:ty => [[$scalar:ty; $dim:literal]; $rows:literal]),* $(,)?) => {
        $(
            impl RowMajor for $matrix {
                type Rows = [[$scalar; $dim]; $rows];

                fn from_row_arrays(rows: &Self::Rows) -> Self {
                    Self::from_cols_array_2d(rows).transpose()
                }

                fn to_row_arrays(&self) -> Self::Rows {
                    self.transpose().to_cols_array_2d()
                }
            }
        )*
    };
}

impl_row_major! {
    Mat2 => [[f32; 2]; 2],
    Mat3 => [[f32; 3]; 3],
    DMat2 => [[f64; 2]; 2],
    DMat3 => [[f64; 3]; 3],
}
