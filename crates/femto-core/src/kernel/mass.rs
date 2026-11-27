//! Mass matrices: the weak form `rho * v * u`.
//!
//! Valid for every affine cell, including boundary cells, because linear shape functions
//! integrate in closed form: the integral of `N_a * N_b` over a simplex with `N` nodes is
//! `V * (1 + delta_ab) / (N * (N + 1))`.

use crate::Scalar;
use crate::element::AffineCell;

/// Writes the consistent mass matrix into `out`.
///
/// `density` is constant over the cell. The entries sum to the cell's mass,
/// `density * measure`. For a vector-valued field the same matrix applies to each component.
pub fn consistent<S, C, const D: usize, const R: usize, const N: usize>(
    cell: &C,
    density: S,
    out: &mut [[S; N]; N],
) where
    S: Scalar,
    C: AffineCell<S, D, R, N>,
{
    let off_diagonal = density * cell.measure() / pair_count::<S, N>();
    let diagonal = off_diagonal + off_diagonal;

    for (a, row) in out.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            *entry = if a == b { diagonal } else { off_diagonal };
        }
    }
}

/// Writes the row-sum lumped mass matrix, a diagonal, into `out`.
///
/// Every node receives an equal share of the cell's mass. Lumping keeps the total mass and
/// makes the matrix trivially invertible, at the price of a slightly different dispersion.
pub fn lumped<S, C, const D: usize, const R: usize, const N: usize>(
    cell: &C,
    density: S,
    out: &mut [S; N],
) where
    S: Scalar,
    C: AffineCell<S, D, R, N>,
{
    let mut node_count = S::ZERO;

    for _ in 0..N {
        node_count += S::ONE;
    }

    out.fill(density * cell.measure() / node_count);
}

/// Returns `N * (N + 1)` as a scalar, the denominator of the consistent mass entries.
fn pair_count<S: Scalar, const N: usize>() -> S {
    let mut nodes = S::ZERO;

    for _ in 0..N {
        nodes += S::ONE;
    }

    nodes * (nodes + S::ONE)
}

#[cfg(test)]
mod tests {
    use super::{consistent, lumped};
    use crate::element::{AffineCell, Edge2, Tet4, Tri3, shape_functions};
    use crate::quadrature::triangle;
    use crate::testing::{assert_all_close, assert_close};

    /// The closed form equals numerical integration of `N_a * N_b` on a triangle.
    #[test]
    fn consistent_mass_matches_quadrature() {
        let cell = Tri3::new([[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]]).unwrap();
        let density = 2.5;
        let mut matrix = [[0.0; 3]; 3];
        let mut integrated = [[0.0; 3]; 3];

        consistent(&cell, density, &mut matrix);

        for point in triangle::degree2::<f64>() {
            let shape: [f64; 3] = shape_functions(point.position);

            for a in 0..3 {
                for b in 0..3 {
                    integrated[a][b] +=
                        density * cell.measure() * point.weight * shape[a] * shape[b];
                }
            }
        }

        for (row, expected) in matrix.iter().zip(&integrated) {
            assert_all_close(row, expected, 1e-14);
        }
    }

    /// Consistent and lumped matrices both carry the cell's total mass.
    #[test]
    fn total_mass_is_preserved() {
        let cell = Tet4::new([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        ])
        .unwrap();
        let mut matrix = [[0.0; 4]; 4];
        let mut diagonal = [0.0; 4];

        consistent(&cell, 3.0, &mut matrix);
        lumped(&cell, 3.0, &mut diagonal);

        assert_close(matrix.iter().flatten().sum(), 12.0, 1e-13);
        assert_all_close(&diagonal, &[3.0; 4], 1e-14);
    }

    /// On an edge the consistent mass is `rho * L / 6 * [[2, 1], [1, 2]]`.
    #[test]
    fn edge_mass_matches_the_textbook() {
        let edge = Edge2::new([[0.0, 0.0], [6.0, 0.0]]).unwrap();
        let mut matrix = [[0.0; 2]; 2];

        consistent(&edge, 1.0, &mut matrix);

        assert_all_close(&matrix[0], &[2.0, 1.0], 1e-15);
        assert_all_close(&matrix[1], &[1.0, 2.0], 1e-15);
    }
}
