//! Level-one vector operations on slices.
//!
//! # Reductions and the `simd` feature
//!
//! [`dot`] and [`norm`] are the reductions of every solve. Without the `simd` feature they
//! are [`dot_sequential`]: one running sum, left to right. That order is the reference, and
//! a summation order is part of a result's bits.
//!
//! With the `simd` feature they use [`dot_lanes`] instead: [`LANES`] independent partial
//! sums, which the compiler maps onto vector registers, combined in a fixed tree at the end.
//! This is plain portable code, so it gives the same bits on every target, but other bits
//! than the sequential sum; the difference is rounding, a few units in the last place
//! relative to the sum of magnitudes. Solves therefore stay deterministic with the feature
//! on, while their iterates and iteration counts may differ in the last digits from a build
//! without it. Element-wise operations (`axpy`, `xpby`) are unaffected: they do not depend
//! on an order.

use crate::Scalar;

/// Number of independent partial sums of [`dot_lanes`].
///
/// Eight covers a 256-bit register of `f32` and two 256-bit or four 128-bit registers of
/// `f64`. It is part of the result: changing it changes the summation order.
pub const LANES: usize = 8;

/// Returns the Euclidean inner product. Extra entries of the longer slice are ignored.
///
/// Dispatches to [`dot_lanes`] with the `simd` feature and to [`dot_sequential`] without it,
/// see the [module documentation](self).
#[must_use]
pub fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    #[cfg(feature = "simd")]
    let sum = dot_lanes(a, b);
    #[cfg(not(feature = "simd"))]
    let sum = dot_sequential(a, b);

    sum
}

/// Returns the Euclidean norm, from [`dot`].
#[must_use]
pub fn norm<S: Scalar>(a: &[S]) -> S {
    dot(a, a).sqrt()
}

/// Returns the inner product as one running sum from the first entry to the last.
///
/// The reference order, independent of features. Extra entries of the longer slice are
/// ignored.
#[must_use]
pub fn dot_sequential<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter()
        .zip(b)
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// Returns the inner product from [`LANES`] partial sums.
///
/// Entry `i` of the common prefix whose length is a multiple of [`LANES`] goes to partial
/// sum `i % LANES`; the partial sums are combined pairwise, `(0 + 4) + (2 + 6)` and so on,
/// and the remaining entries are added last, in order. The order is fixed, so the result
/// is the same on every target. Extra entries of the longer slice are ignored.
#[cfg(feature = "simd")]
#[must_use]
pub fn dot_lanes<S: Scalar>(a: &[S], b: &[S]) -> S {
    let length = a.len().min(b.len());
    let (a, b) = (&a[..length], &b[..length]);
    let mut partial = [S::ZERO; LANES];

    for (left, right) in a.chunks_exact(LANES).zip(b.chunks_exact(LANES)) {
        for ((sum, &x), &y) in partial.iter_mut().zip(left).zip(right) {
            *sum += x * y;
        }
    }

    let tail = length - length % LANES;

    combine(partial) + dot_sequential(&a[tail..], &b[tail..])
}

/// Adds the partial sums of [`dot_lanes`] pairwise, halving their number each round.
#[cfg(feature = "simd")]
fn combine<S: Scalar>(mut partial: [S; LANES]) -> S {
    let mut width = LANES;

    while width > 1 {
        width /= 2;

        for index in 0..width {
            partial[index] += partial[index + width];
        }
    }

    partial[0]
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
    extern crate std;

    use std::vec::Vec;

    use proptest::prelude::*;

    use super::{axpy, dot, dot_sequential, norm, xpby};
    use crate::solve::testing::{assert_all_close, assert_close};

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

    /// Returns `count` values in `[-1, 1]` from a simple deterministic sequence.
    fn values(count: usize, seed: u32) -> Vec<f64> {
        (0..count)
            .map(|index| {
                let mixed = (u32::try_from(index).unwrap() ^ seed).wrapping_mul(0x9E37_79B9);
                f64::from(mixed) / f64::from(u32::MAX) * 2.0 - 1.0
            })
            .collect()
    }

    proptest! {
        /// Whatever the feature set, `dot` agrees with the sequential sum to rounding, for
        /// every length including those below and between multiples of the lane count.
        #[test]
        fn dot_agrees_with_the_sequential_sum(length in 0_usize..200, seed in any::<u32>()) {
            let a = values(length, seed);
            let b = values(length, !seed);
            let magnitude = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum::<f64>();

            prop_assert!((dot(&a, &b) - dot_sequential(&a, &b)).abs() <= 1e-14 * magnitude.max(1.0));
        }
    }

    /// Extra entries of the longer slice are ignored by every variant.
    #[test]
    fn extra_entries_are_ignored() {
        let a = values(19, 3);
        let b = values(23, 5);

        assert_eq!(dot(&a, &b).to_bits(), dot(&a, &b[..19]).to_bits());
        assert_eq!(
            dot_sequential(&a, &b).to_bits(),
            dot_sequential(&a, &b[..19]).to_bits()
        );
    }
}
