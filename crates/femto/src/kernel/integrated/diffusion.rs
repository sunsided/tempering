//! Isotropic diffusion `k * grad(v) . grad(u)` on any element.

use crate::element::Element;
use crate::vector::{dot, scale};
use crate::{Error, Scalar};

/// Writes the element stiffness matrix `k * integral(grad(N_a) . grad(N_b))` into `out`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn stiffness<S, E, const D: usize, const N: usize>(
    element: &E,
    conductivity: S,
    out: &mut [[S; N]; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [[S::ZERO; N]; N];

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let factor = conductivity * point.weight * evaluation.density;

        for (row, test) in out.iter_mut().zip(&evaluation.gradients) {
            for (entry, trial) in row.iter_mut().zip(&evaluation.gradients) {
                *entry += factor * dot(test, trial);
            }
        }
    }

    Ok(())
}

/// Writes the product of the element stiffness matrix with `values` into `out`, without
/// forming the matrix.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn apply<S, E, const D: usize, const N: usize>(
    element: &E,
    conductivity: S,
    values: &[S; N],
    out: &mut [S; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [S::ZERO; N];

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let flux = scale(
            &evaluation.scalar_gradient(values),
            conductivity * point.weight * evaluation.density,
        );

        for (entry, test) in out.iter_mut().zip(&evaluation.gradients) {
            *entry += dot(test, &flux);
        }
    }

    Ok(())
}

/// Writes the diagonal of the element stiffness matrix into `out`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn diagonal<S, E, const D: usize, const N: usize>(
    element: &E,
    conductivity: S,
    out: &mut [S; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [S::ZERO; N];

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let factor = conductivity * point.weight * evaluation.density;

        for (entry, gradient) in out.iter_mut().zip(&evaluation.gradients) {
            *entry += factor * dot(gradient, gradient);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{apply, diagonal, stiffness};
    use crate::element::{Element, Hex8, Quad4, Quad8, Tet4, Tet10, Tri3, Tri6};
    use crate::kernel;
    use crate::testing::{assert_all_close, assert_close};

    /// Asserts symmetry, zero row sums, and agreement of `apply` and `diagonal` with the
    /// matrix for one element.
    fn assert_consistent<E: Element<f64, D, N>, const D: usize, const N: usize>(element: &E) {
        let mut matrix = [[0.0; N]; N];
        let mut product = [0.0; N];
        let mut diagonal_entries = [0.0; N];
        let values: [f64; N] = core::array::from_fn(|a| f64::from(u8::try_from(a).unwrap()).sin());

        stiffness(element, 1.5, &mut matrix).unwrap();
        apply(element, 1.5, &values, &mut product).unwrap();
        diagonal(element, 1.5, &mut diagonal_entries).unwrap();

        for (a, row) in matrix.iter().enumerate() {
            let expected: f64 = row.iter().zip(values).map(|(k, u)| k * u).sum();

            assert_close(row.iter().sum(), 0.0, 1e-12);
            assert_close(product[a], expected, 1e-12);
            assert_close(diagonal_entries[a], row[a], 0.0);

            for (b, &entry) in row.iter().enumerate() {
                assert_close(entry, matrix[b][a], 1e-12);
            }
        }
    }

    /// The quadrature kernel equals the closed form on the affine cells.
    #[test]
    fn affine_cells_match_the_closed_form() {
        let triangle = Tri3::new([[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]]).unwrap();
        let tetrahedron = Tet4::new([
            [0.5, -1.0, 0.25],
            [3.0, 0.25, 0.0],
            [1.0, 2.0, -0.5],
            [1.5, 0.5, 2.0],
        ])
        .unwrap();
        let mut closed = [[0.0; 3]; 3];
        let mut integrated = [[0.0; 3]; 3];
        let mut closed_tet = [[0.0; 4]; 4];
        let mut integrated_tet = [[0.0; 4]; 4];

        kernel::diffusion::stiffness(&triangle, 2.0, &mut closed);
        stiffness(&triangle, 2.0, &mut integrated).unwrap();
        kernel::diffusion::stiffness(&tetrahedron, 2.0, &mut closed_tet);
        stiffness(&tetrahedron, 2.0, &mut integrated_tet).unwrap();

        assert_all_close(closed.as_flattened(), integrated.as_flattened(), 1e-14);
        assert_all_close(
            closed_tet.as_flattened(),
            integrated_tet.as_flattened(),
            1e-14,
        );
    }

    /// The unit square as one bilinear quadrilateral has the textbook matrix
    /// `[4 -1 -2 -1] / 6` in its first row.
    #[test]
    fn unit_square_matches_the_textbook() {
        let cell = Quad4::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).unwrap();
        let mut matrix = [[0.0; 4]; 4];

        stiffness(&cell, 6.0, &mut matrix).unwrap();

        assert_all_close(&matrix[0], &[4.0, -1.0, -2.0, -1.0], 1e-14);
    }

    /// Every element produces a symmetric matrix with zero row sums.
    #[test]
    fn every_element_is_consistent() {
        assert_consistent(
            &Quad4::new([[0.0, 0.0], [2.0, -0.25], [2.5, 1.5], [-0.25, 1.0]]).unwrap(),
        );
        assert_consistent(
            &Tri6::new([
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, -0.05],
                [0.5, 0.5],
                [0.0, 0.5],
            ])
            .unwrap(),
        );
        assert_consistent(
            &Quad8::new([
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [2.1, 0.5],
                [1.0, 1.0],
                [0.0, 0.5],
            ])
            .unwrap(),
        );
        assert_consistent(
            &Hex8::new([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.2, 1.1, 1.1],
                [0.0, 1.0, 1.0],
            ])
            .unwrap(),
        );
        assert_consistent(
            &Tet10::new([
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
            .unwrap(),
        );
    }
}
