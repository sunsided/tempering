//! One-dimensional Gauss-Legendre points on `[-1, 1]` and their tensor products.

use super::QuadraturePoint;
use crate::Scalar;

/// `1 / sqrt(3)`, the positive point of the two-point rule.
const INV_SQRT3: f64 = 0.577_350_269_189_625_8;

/// `sqrt(3 / 5)`, the positive point of the three-point rule.
const SQRT_3_5: f64 = 0.774_596_669_241_483_4;

/// The one-point rule on `[-1, 1]` as `(point, weight)` pairs with weights summing to one.
pub(super) const fn points1() -> [(f64, f64); 1] {
    [(0.0, 1.0)]
}

/// The two-point rule on `[-1, 1]`.
pub(super) const fn points2() -> [(f64, f64); 2] {
    [(-INV_SQRT3, 0.5), (INV_SQRT3, 0.5)]
}

/// The three-point rule on `[-1, 1]`.
pub(super) const fn points3() -> [(f64, f64); 3] {
    [
        (-SQRT_3_5, 5.0 / 18.0),
        (0.0, 4.0 / 9.0),
        (SQRT_3_5, 5.0 / 18.0),
    ]
}

/// Builds the `R`-fold tensor product of a one-dimensional rule with `K` points.
///
/// Point `p` takes the one-dimensional point `(p / K^r) % K` along axis `r`, so the first
/// axis varies fastest. `M` must be `K^R`; anything else fails to compile.
pub(super) fn tensor<S: Scalar, const K: usize, const R: usize, const M: usize>(
    points: &[(f64, f64); K],
) -> [QuadraturePoint<S, R>; M] {
    const { assert!(M == power(K, R), "a tensor rule has K^R points") };

    core::array::from_fn(|index| {
        let mut position = [0.0; R];
        let mut weight = 1.0;
        let mut rest = index;

        for coordinate in &mut position {
            let (point, factor) = points[rest % K];
            *coordinate = point;
            weight *= factor;
            rest /= K;
        }

        QuadraturePoint::from_f64(position, weight)
    })
}

/// Returns `base^exponent`, for the compile-time size check of [`tensor`].
const fn power(base: usize, exponent: usize) -> usize {
    let mut result = 1;
    let mut remaining = exponent;

    while remaining > 0 {
        result *= base;
        remaining -= 1;
    }

    result
}
