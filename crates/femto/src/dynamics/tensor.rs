//! Operations on 3 x 3 tensors stored as arrays of rows.

use crate::Scalar;

/// A 3 x 3 tensor, indexed `[row][column]`.
pub type Mat3<S> = [[S; 3]; 3];

/// Number of Newton iterations after which [`polar_rotation`] gives up.
const POLAR_ITERATIONS: usize = 32;

/// Returns the identity tensor.
#[must_use]
pub fn identity<S: Scalar>() -> Mat3<S> {
    core::array::from_fn(|i| core::array::from_fn(|j| if i == j { S::ONE } else { S::ZERO }))
}

/// Returns the transpose.
#[must_use]
pub fn transpose<S: Scalar>(a: &Mat3<S>) -> Mat3<S> {
    core::array::from_fn(|i| core::array::from_fn(|j| a[j][i]))
}

/// Returns the matrix product `a b`.
#[must_use]
pub fn mul<S: Scalar>(a: &Mat3<S>, b: &Mat3<S>) -> Mat3<S> {
    core::array::from_fn(|i| {
        core::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

/// Returns `a + factor * b`.
#[must_use]
pub fn add_scaled<S: Scalar>(a: &Mat3<S>, factor: S, b: &Mat3<S>) -> Mat3<S> {
    core::array::from_fn(|i| core::array::from_fn(|j| a[i][j] + factor * b[i][j]))
}

/// Returns `factor * a`.
#[must_use]
pub fn scale<S: Scalar>(a: &Mat3<S>, factor: S) -> Mat3<S> {
    a.map(|row| row.map(|entry| factor * entry))
}

/// Returns the trace.
#[must_use]
pub fn trace<S: Scalar>(a: &Mat3<S>) -> S {
    a[0][0] + a[1][1] + a[2][2]
}

/// Returns the full contraction `a : b`.
#[must_use]
pub fn double_dot<S: Scalar>(a: &Mat3<S>, b: &Mat3<S>) -> S {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// Returns the product of a tensor with a vector.
#[must_use]
pub fn mul_vec<S: Scalar>(a: &Mat3<S>, v: &[S; 3]) -> [S; 3] {
    a.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// Returns the cofactor tensor: the derivative of the determinant with respect to the
/// tensor, equal to `det(a) * a^-T` where `a` is invertible.
#[must_use]
pub fn cofactor<S: Scalar>(a: &Mat3<S>) -> Mat3<S> {
    scale(&cofactor_bilinear(a, a), S::from_f64(0.5))
}

/// Returns the directional derivative of [`cofactor`] at `a` in the direction `da`.
///
/// The cofactor is quadratic in its argument, so the derivative is exact and linear in
/// both arguments.
#[must_use]
pub fn cofactor_differential<S: Scalar>(a: &Mat3<S>, da: &Mat3<S>) -> Mat3<S> {
    cofactor_bilinear(a, da)
}

/// The symmetric bilinear form whose diagonal is twice the cofactor:
/// `B(a, b)[i][j]` sums the two mixed 2 x 2 minors of `a` and `b` that omit row `i` and
/// column `j`.
fn cofactor_bilinear<S: Scalar>(a: &Mat3<S>, b: &Mat3<S>) -> Mat3<S> {
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);

            a[i1][j1] * b[i2][j2] + b[i1][j1] * a[i2][j2]
                - a[i1][j2] * b[i2][j1]
                - b[i1][j2] * a[i2][j1]
        })
    })
}

/// Returns the determinant.
#[must_use]
pub fn determinant<S: Scalar>(a: &Mat3<S>) -> S {
    let minors = cofactor(a);

    a[0][0] * minors[0][0] + a[0][1] * minors[0][1] + a[0][2] * minors[0][2]
}

/// Returns the inverse, or `None` if the determinant is zero or not finite.
#[must_use]
pub fn inverse<S: Scalar>(a: &Mat3<S>) -> Option<Mat3<S>> {
    let det = determinant(a);
    let reciprocal = S::ONE / det;

    if det == S::ZERO || !reciprocal.is_finite() {
        return None;
    }

    Some(scale(&transpose(&cofactor(a)), reciprocal))
}

/// Returns the rotation `R` of the polar decomposition `f = R S`, with `S` symmetric
/// positive definite, or `None` if `f` does not have a positive, finite determinant or is
/// so close to singular that the iteration leaves the finite numbers.
///
/// Uses Higham's Newton iteration `R <- (R + R^-T) / 2`, which converges quadratically and
/// needs neither an eigensolver nor trigonometry. For a deformation gradient close to a
/// rotation, as in a well-resolved simulation, a handful of iterations reach machine
/// precision.
#[must_use]
pub fn polar_rotation<S: Scalar>(f: &Mat3<S>) -> Option<Mat3<S>> {
    let det = determinant(f);

    if !(det > S::ZERO && det.is_finite()) {
        return None;
    }

    let half = S::from_f64(0.5);
    let tolerance = S::from_f64(16.0) * S::EPSILON;
    let mut rotation = *f;

    for _ in 0..POLAR_ITERATIONS {
        let inverse_transpose = scale(&cofactor(&rotation), S::ONE / determinant(&rotation));
        let next = scale(&add_scaled(&rotation, S::ONE, &inverse_transpose), half);
        let change = add_scaled(&next, -S::ONE, &rotation);
        rotation = next;

        if double_dot(&change, &change).sqrt() <= tolerance {
            break;
        }
    }

    rotation
        .iter()
        .flatten()
        .all(|entry| entry.is_finite())
        .then_some(rotation)
}

/// Returns the skew tensor `W` with `W x = w x x` (cross product) for every `x`.
#[must_use]
pub fn skew<S: Scalar>(w: &[S; 3]) -> Mat3<S> {
    [
        [S::ZERO, -w[2], w[1]],
        [w[2], S::ZERO, -w[0]],
        [-w[1], w[0], S::ZERO],
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        Mat3, cofactor, cofactor_differential, determinant, identity, inverse, mul, polar_rotation,
        skew, transpose,
    };
    use crate::dynamics::testing::{assert_tensor_close, rotation};

    /// A tensor without special structure and with positive determinant.
    const GENERAL: Mat3<f64> = [[1.2, 0.3, -0.1], [0.2, 0.9, 0.4], [-0.3, 0.1, 1.1]];

    /// The determinant, the cofactor and the inverse satisfy their defining identities.
    #[test]
    fn determinant_cofactor_and_inverse_are_consistent() {
        let det = determinant(&GENERAL);
        let product = mul(&GENERAL, &transpose(&cofactor(&GENERAL)));
        let inverse = inverse(&GENERAL).unwrap();

        assert!((det - 1.009).abs() < 1e-12, "{det}");
        assert_tensor_close(&product, &super::scale(&identity(), det), 1e-14);
        assert_tensor_close(&mul(&GENERAL, &inverse), &identity(), 1e-14);
        assert!(super::inverse(&[[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 0.0]]).is_none());
    }

    /// A tensor whose determinant underflows has no usable rotation.
    #[test]
    fn nearly_singular_tensors_have_no_rotation() {
        let tiny = f64::MIN_POSITIVE;
        let squashed = [[tiny, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, 1e300]];

        assert!(polar_rotation(&squashed).is_none());
    }

    /// The cofactor differential matches a central finite difference.
    #[test]
    fn cofactor_differential_matches_finite_differences() {
        let direction = [[0.3, -0.2, 0.5], [0.1, 0.4, -0.6], [0.7, 0.0, -0.1]];
        let step = 1e-6;
        let forward = cofactor(&super::add_scaled(&GENERAL, step, &direction));
        let backward = cofactor(&super::add_scaled(&GENERAL, -step, &direction));
        let difference = super::scale(&super::add_scaled(&forward, -1.0, &backward), 0.5 / step);

        assert_tensor_close(
            &cofactor_differential(&GENERAL, &direction),
            &difference,
            1e-9,
        );
    }

    /// The polar rotation of `R S` is `R`, for a large rotation and a stretch.
    #[test]
    fn polar_rotation_recovers_the_rotation() {
        let turn = rotation([0.3, -0.5, 0.8], 2.5);
        let stretch = [[1.5, 0.2, 0.0], [0.2, 0.8, -0.1], [0.0, -0.1, 1.1]];

        let recovered = polar_rotation(&mul(&turn, &stretch)).unwrap();

        assert_tensor_close(&recovered, &turn, 1e-13);
        assert!((determinant(&recovered) - 1.0).abs() < 1e-13);
    }

    /// Singular and inverted tensors have no proper polar rotation.
    #[test]
    fn inverted_tensors_have_no_rotation() {
        let mirrored = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        assert!(polar_rotation(&mirrored).is_none());
        assert!(polar_rotation(&[[0.0; 3]; 3]).is_none());
        assert!(polar_rotation(&[[f64::NAN; 3]; 3]).is_none());
    }

    /// The skew tensor of a vector acts as a cross product.
    #[test]
    fn skew_is_the_cross_product() {
        let product = super::mul_vec(&skew(&[1.0, 0.0, 0.0]), &[0.0, 1.0, 0.0]);

        assert_tensor_close(&[product; 3], &[[0.0, 0.0, 1.0]; 3], 0.0);
    }
}
