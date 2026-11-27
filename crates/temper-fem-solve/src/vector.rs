//! Level-one vector operations on slices.

use temper_fem_core::Scalar;

/// Returns the Euclidean inner product. Extra entries of the longer slice are ignored.
pub(crate) fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter()
        .zip(b)
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// Returns the Euclidean norm.
pub(crate) fn norm<S: Scalar>(a: &[S]) -> S {
    dot(a, a).sqrt()
}

/// Adds `factor * x` to `y` in place.
pub(crate) fn axpy<S: Scalar>(factor: S, x: &[S], y: &mut [S]) {
    for (target, &source) in y.iter_mut().zip(x) {
        *target += factor * source;
    }
}

/// Replaces `y` by `x + factor * y` in place.
pub(crate) fn xpby<S: Scalar>(x: &[S], factor: S, y: &mut [S]) {
    for (target, &source) in y.iter_mut().zip(x) {
        *target = source + factor * *target;
    }
}

#[cfg(test)]
mod tests {
    use super::{axpy, dot, norm, xpby};
    use crate::testing::{assert_all_close, assert_close};

    /// The four operations agree with hand-computed values.
    #[test]
    fn operations_match_hand_computation() {
        let mut y = [1.0, 2.0];
        let mut z = [1.0, 2.0];

        axpy(2.0, &[3.0, 4.0], &mut y);
        xpby(&[3.0, 4.0], 2.0, &mut z);

        assert_all_close(&y, &[7.0, 10.0], 0.0);
        assert_all_close(&z, &[5.0, 8.0], 0.0);
        assert_close(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0, 0.0);
        assert_close(norm(&[3.0, 4.0]), 5.0, 0.0);
    }
}
