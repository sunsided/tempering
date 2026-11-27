//! Small fixed-size vector helpers shared by the elements and kernels.

use crate::Scalar;

/// Returns `a - b` component by component.
pub(crate) fn sub<S: Scalar, const D: usize>(a: &[S; D], b: &[S; D]) -> [S; D] {
    core::array::from_fn(|i| a[i] - b[i])
}

/// Returns the Euclidean inner product of two vectors.
pub(crate) fn dot<S: Scalar, const D: usize>(a: &[S; D], b: &[S; D]) -> S {
    a.iter()
        .zip(b)
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// Returns `v` multiplied by `factor`.
pub(crate) fn scale<S: Scalar, const D: usize>(v: &[S; D], factor: S) -> [S; D] {
    v.map(|component| component * factor)
}

/// Returns the right-handed cross product `a x b`.
pub(crate) fn cross<S: Scalar>(a: &[S; 3], b: &[S; 3]) -> [S; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Returns the squared length of the longest edge between any two of the given vertices.
///
/// NaN coordinates are ignored by the maximum; the caller checks finiteness separately.
pub(crate) fn longest_edge_squared<S: Scalar, const D: usize, const N: usize>(
    vertices: &[[S; D]; N],
) -> S {
    let mut longest = S::ZERO;

    for (index, a) in vertices.iter().enumerate() {
        for b in &vertices[index + 1..] {
            let edge = sub(a, b);
            longest = longest.max(dot(&edge, &edge));
        }
    }

    longest
}

#[cfg(test)]
mod tests {
    use super::{cross, dot, longest_edge_squared, scale, sub};
    use crate::testing::{assert_all_close, assert_close};

    /// The cross product of the first two axes is the third.
    #[test]
    fn cross_of_axes_is_right_handed() {
        let third = cross(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]);

        assert_all_close(&third, &[0.0, 0.0, 1.0], 0.0);
    }

    /// Difference, scaling and inner product agree with hand-computed values.
    #[test]
    fn elementary_operations() {
        assert_all_close(&sub(&[3.0, 5.0], &[1.0, 7.0]), &[2.0, -2.0], 0.0);
        assert_all_close(&scale(&[1.0, -2.0], 3.0), &[3.0, -6.0], 0.0);
        assert_close(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0, 0.0);
    }

    /// The longest edge of a 3-4-5 triangle is its hypotenuse.
    #[test]
    fn longest_edge_is_the_hypotenuse() {
        let squared = longest_edge_squared(&[[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]]);

        assert_close(squared, 25.0, 0.0);
    }
}
