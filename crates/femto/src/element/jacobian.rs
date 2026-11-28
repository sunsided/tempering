//! Determinants and inverses of the small Jacobian matrices of reference maps.
//!
//! Matrices up to `3 x 3` are embedded in a `3 x 3` matrix padded with the identity, so
//! one closed-form cofactor formula serves every dimension the crate supports.

use crate::Scalar;
use crate::vector::{cross, dot};

/// Returns the Jacobian `J[i][r] = sum_a x_a[i] * dN_a / dxi_r` of the reference map.
pub(crate) fn jacobian<S: Scalar, const D: usize, const R: usize, const N: usize>(
    nodes: &[[S; D]; N],
    derivatives: &[[S; R]; N],
) -> [[S; R]; D] {
    let mut jacobian = [[S::ZERO; R]; D];

    for (node, slopes) in nodes.iter().zip(derivatives) {
        for (row, &coordinate) in jacobian.iter_mut().zip(node) {
            for (entry, &slope) in row.iter_mut().zip(slopes) {
                *entry += coordinate * slope;
            }
        }
    }

    jacobian
}

/// Returns the determinant and the inverse of a square matrix with `D <= 3`.
///
/// The inverse is meaningless when the determinant is zero or not finite; callers check
/// the determinant first.
pub(crate) fn invert<S: Scalar, const D: usize>(matrix: &[[S; D]; D]) -> (S, [[S; D]; D]) {
    const { assert!(D >= 1 && D <= 3, "reference maps have dimension 1, 2 or 3") };

    let padded = pad(matrix);
    let columns = [0, 1, 2].map(|column| padded.map(|row| row[column]));
    let cofactors = [
        cross(&columns[1], &columns[2]),
        cross(&columns[2], &columns[0]),
        cross(&columns[0], &columns[1]),
    ];
    let determinant = dot(&columns[0], &cofactors[0]);
    let inverse_determinant = S::ONE / determinant;
    let inverse =
        core::array::from_fn(|r| core::array::from_fn(|i| cofactors[r][i] * inverse_determinant));

    (determinant, inverse)
}

/// Returns the measure density `sqrt(det(J^T J))` of a map from `R` reference dimensions
/// into `D >= R` spatial ones: the length of the tangent for `R = 1`, the area of the
/// parallelogram of the two tangents for `R = 2`.
pub(crate) fn gram_density<S: Scalar, const D: usize, const R: usize>(jacobian: &[[S; R]; D]) -> S {
    const { assert!(R >= 1 && R <= 2 && R < D, "facets have dimension 1 or 2") };

    let tangent = |r: usize| -> [S; D] { core::array::from_fn(|i| jacobian[i][r]) };
    let first = tangent(0);
    let first_squared = dot(&first, &first);

    if R == 1 {
        return first_squared.sqrt();
    }

    let second = tangent(1);
    let mixed = dot(&first, &second);
    let gram = first_squared * dot(&second, &second) - mixed * mixed;

    gram.max(S::ZERO).sqrt()
}

/// Embeds a `D x D` matrix in the top-left corner of the `3 x 3` identity.
fn pad<S: Scalar, const D: usize>(matrix: &[[S; D]; D]) -> [[S; 3]; 3] {
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            if i < D && j < D {
                matrix[i][j]
            } else if i == j {
                S::ONE
            } else {
                S::ZERO
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::{gram_density, invert};
    use crate::testing::assert_close;

    /// The inverse of a 2 x 2 matrix times the matrix is the identity.
    #[test]
    fn two_by_two_inverse() {
        let matrix = [[2.0, 1.0], [0.5, 3.0]];
        let (determinant, inverse) = invert(&matrix);

        assert_close(determinant, 5.5, 1e-15);

        for (i, row) in matrix.iter().enumerate() {
            for j in 0..2 {
                let product: f64 = row.iter().zip(&inverse).map(|(a, b)| a * b[j]).sum();

                assert_close(product, f64::from(u8::from(i == j)), 1e-15);
            }
        }
    }

    /// One- and three-dimensional matrices invert as well.
    #[test]
    fn other_dimensions_invert() {
        let (line, line_inverse) = invert(&[[4.0]]);
        let (volume, _) = invert(&[[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [4.0, 0.0, 1.0]]);

        assert_close(line, 4.0, 0.0);
        assert_close(line_inverse[0][0], 0.25, 0.0);
        assert_close(volume, 25.0, 1e-14);
    }

    /// The Gram density of a tangent is its length, of two tangents their parallelogram.
    #[test]
    fn gram_density_is_length_or_area() {
        assert_close(gram_density(&[[3.0], [4.0]]), 5.0, 1e-15);
        assert_close(
            gram_density(&[[2.0, 0.0], [0.0, 3.0], [0.0, 0.0]]),
            6.0,
            1e-15,
        );
    }

    /// Tangents that are not orthogonal span the parallelogram their Gram determinant
    /// gives: here a base of one and a height of one.
    #[test]
    fn gram_density_handles_oblique_tangents() {
        assert_close(
            gram_density(&[[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]),
            1.0,
            1e-15,
        );
    }
}
