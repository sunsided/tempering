//! Isotropic diffusion: the weak form `k * grad(v) . grad(u)`.
//!
//! This is the stiffness term of steady heat conduction and of the Poisson equation
//! `-div(k grad u) = f`.

use crate::Scalar;
use crate::element::LinearSimplex;
use crate::vector::{dot, scale};

/// Writes the element stiffness matrix `k * V * grad(N_a) . grad(N_b)` into `out`.
///
/// `conductivity` is the isotropic coefficient `k`, constant over the cell. The matrix is
/// symmetric and positive semidefinite; its only null vector is the constant field.
pub fn stiffness<S, C, const D: usize, const N: usize>(
    cell: &C,
    conductivity: S,
    out: &mut [[S; N]; N],
) where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    let factor = conductivity * cell.measure();
    let gradients = cell.gradients();

    for (row, test) in out.iter_mut().zip(gradients) {
        for (entry, trial) in row.iter_mut().zip(gradients) {
            *entry = factor * dot(test, trial);
        }
    }
}

/// Writes the product of the element stiffness matrix with `values` into `out`, without
/// forming the matrix.
///
/// This is the element contribution to a matrix-free operator application: the flux
/// `k * grad(u)` is computed once and tested against each shape gradient.
pub fn apply<S, C, const D: usize, const N: usize>(
    cell: &C,
    conductivity: S,
    values: &[S; N],
    out: &mut [S; N],
) where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    let flux = scale(&cell.scalar_gradient(values), conductivity * cell.measure());

    for (entry, test) in out.iter_mut().zip(cell.gradients()) {
        *entry = dot(test, &flux);
    }
}

#[cfg(test)]
mod tests {
    use super::{apply, stiffness};
    use crate::element::{Tet4, Tri3};
    use crate::testing::{assert_all_close, assert_close};

    /// The stiffness of the unit right triangle is the textbook matrix.
    #[test]
    fn unit_right_triangle_matches_the_textbook() {
        let cell = Tri3::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]).unwrap();
        let mut matrix = [[0.0; 3]; 3];

        stiffness(&cell, 2.0, &mut matrix);

        assert_all_close(&matrix[0], &[2.0, -1.0, -1.0], 1e-15);
        assert_all_close(&matrix[1], &[-1.0, 1.0, 0.0], 1e-15);
        assert_all_close(&matrix[2], &[-1.0, 0.0, 1.0], 1e-15);
    }

    /// The matrix is symmetric, its rows sum to zero, and it does not depend on the size of
    /// a triangle, only on its shape.
    #[test]
    #[expect(
        clippy::needless_range_loop,
        reason = "the indices are the mathematical subject of the assertion"
    )]
    fn triangle_stiffness_is_symmetric_and_scale_invariant() {
        let vertices = [[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]];
        let scaled = vertices.map(|vertex| vertex.map(|coordinate: f64| 7.0 * coordinate));
        let mut matrix = [[0.0; 3]; 3];
        let mut scaled_matrix = [[0.0; 3]; 3];

        stiffness(&Tri3::new(vertices).unwrap(), 1.0, &mut matrix);
        stiffness(&Tri3::new(scaled).unwrap(), 1.0, &mut scaled_matrix);

        for a in 0..3 {
            assert_close(matrix[a].iter().sum(), 0.0, 1e-15);
            assert_all_close(&matrix[a], &scaled_matrix[a], 1e-14);

            for b in 0..3 {
                assert_close(matrix[a][b], matrix[b][a], 1e-15);
            }
        }
    }

    /// The matrix-free application equals the matrix-vector product, and the quadratic
    /// form is the integral of `k * |grad u|^2`.
    #[test]
    fn apply_agrees_with_the_matrix_on_a_tetrahedron() {
        let cell = Tet4::new([
            [0.5, -1.0, 0.25],
            [3.0, 0.25, 0.0],
            [1.0, 2.0, -0.5],
            [1.5, 0.5, 2.0],
        ])
        .unwrap();
        let values = [1.0, -2.0, 0.5, 3.0];
        let mut matrix = [[0.0; 4]; 4];
        let mut product = [0.0; 4];

        stiffness(&cell, 1.5, &mut matrix);
        apply(&cell, 1.5, &values, &mut product);

        let expected = matrix.map(|row| row.iter().zip(values).map(|(k, u)| k * u).sum::<f64>());
        let energy: f64 = product.iter().zip(values).map(|(f, u)| f * u).sum();

        assert_all_close(&product, &expected, 1e-13);
        assert!(energy > 0.0);
        assert_close(product.iter().sum(), 0.0, 1e-13);
    }
}
