//! Mass matrices `rho * v * u` on any element.

use crate::element::Element;
use crate::{Error, Scalar};

/// Writes the consistent mass matrix `rho * integral(N_a * N_b)` into `out`.
///
/// `density` is constant over the cell. The entries sum to the cell's mass. For a
/// vector-valued field the same matrix applies to each component.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn consistent<S, E, const D: usize, const N: usize>(
    element: &E,
    density: S,
    out: &mut [[S; N]; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [[S::ZERO; N]; N];

    for point in E::mass_rule().as_ref() {
        let shape = element.shape(point.position);
        let factor = density * point.weight * element.density(point.position)?;

        for (row, &test) in out.iter_mut().zip(&shape) {
            for (entry, &trial) in row.iter_mut().zip(&shape) {
                *entry += factor * test * trial;
            }
        }
    }

    Ok(())
}

/// Writes a lumped (diagonal) mass matrix into `out`, by diagonal scaling.
///
/// The diagonal of the consistent matrix is scaled so that it carries the cell's total
/// mass (Hinton, Rock and Zienkiewicz, 1976). Unlike row-sum lumping, which gives zero or
/// negative masses at the corners of [`Tri6`](crate::element::Tri6) and
/// [`Tet10`](crate::element::Tet10), every entry is positive. For linear simplices and
/// undistorted bilinear and trilinear cells both schemes agree.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn lumped<S, E, const D: usize, const N: usize>(
    element: &E,
    density: S,
    out: &mut [S; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [S::ZERO; N];

    let mut total = S::ZERO;

    for point in E::mass_rule().as_ref() {
        let shape = element.shape(point.position);
        let factor = density * point.weight * element.density(point.position)?;

        total += factor;

        for (entry, &value) in out.iter_mut().zip(&shape) {
            *entry += factor * value * value;
        }
    }

    let diagonal_sum = out.iter().fold(S::ZERO, |sum, &entry| sum + entry);
    let scale = total / diagonal_sum;

    for entry in out.iter_mut() {
        *entry *= scale;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{consistent, lumped};
    use crate::element::{Hex8, Quad4, Tet4, Tet10, Tri6};
    use crate::kernel;
    use crate::testing::{assert_all_close, assert_close};

    /// The quadrature kernel equals the closed form on a tetrahedron.
    #[test]
    fn affine_tetrahedron_matches_the_closed_form() {
        let cell = Tet4::new([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        ])
        .unwrap();
        let mut closed = [[0.0; 4]; 4];
        let mut integrated = [[0.0; 4]; 4];

        kernel::mass::consistent(&cell, 3.0, &mut closed);
        consistent(&cell, 3.0, &mut integrated).unwrap();

        assert_all_close(closed.as_flattened(), integrated.as_flattened(), 1e-14);
    }

    /// The unit square has the textbook bilinear mass matrix `[4 2 1 2] / 36`.
    #[test]
    fn unit_square_matches_the_textbook() {
        let cell = Quad4::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).unwrap();
        let mut matrix = [[0.0; 4]; 4];
        let mut diagonal = [0.0; 4];

        consistent(&cell, 36.0, &mut matrix).unwrap();
        lumped(&cell, 36.0, &mut diagonal).unwrap();

        assert_all_close(&matrix[0], &[4.0, 2.0, 1.0, 2.0], 1e-13);
        assert_all_close(&diagonal, &[9.0; 4], 1e-13);
    }

    /// Quadratic simplices: the consistent matrix carries the total mass and the lumped one
    /// is positive everywhere, with the classic 1/57 corner share for the triangle
    /// (`3/57 = 1/19`).
    #[test]
    fn quadratic_lumping_is_positive() {
        let triangle = Tri6::new([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [0.5, 0.5],
            [0.0, 0.5],
        ])
        .unwrap();
        let tetrahedron = Tet10::new([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ])
        .unwrap();
        let mut matrix = [[0.0; 6]; 6];
        let mut diagonal = [0.0; 6];
        let mut spatial = [0.0; 10];

        consistent(&triangle, 2.0, &mut matrix).unwrap();
        lumped(&triangle, 2.0, &mut diagonal).unwrap();
        lumped(&tetrahedron, 6.0, &mut spatial).unwrap();

        assert_close(matrix.as_flattened().iter().sum(), 1.0, 1e-14);
        assert_close(diagonal.iter().sum(), 1.0, 1e-14);
        assert_close(diagonal[0], 1.0 / 19.0, 1e-14);
        assert_close(spatial.iter().sum(), 1.0, 1e-14);
        assert!(spatial.iter().all(|&mass| mass > 0.0));
    }

    /// A hexahedron's mass is its density times its volume.
    #[test]
    fn hexahedron_mass_is_density_times_volume() {
        let cell = Hex8::new([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [2.0, 0.0, 3.0],
            [2.0, 1.0, 3.0],
            [0.0, 1.0, 3.0],
        ])
        .unwrap();
        let mut matrix = [[0.0; 8]; 8];

        consistent(&cell, 0.5, &mut matrix).unwrap();

        assert_close(matrix.as_flattened().iter().sum(), 3.0, 1e-13);
    }
}
