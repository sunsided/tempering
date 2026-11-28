//! Tensor-product Gauss-Legendre rules on the reference square `[-1, 1]^2`.
//!
//! A rule with `k` points per axis is exact for polynomials of degree `2k - 1` in each
//! coordinate separately. All weights are positive and all points interior.

use super::{QuadraturePoint, gauss};
use crate::Scalar;

/// The centre rule: one point, exact for bilinear polynomials.
#[must_use]
pub fn gauss1<S: Scalar>() -> [QuadraturePoint<S, 2>; 1] {
    gauss::tensor(&gauss::points1())
}

/// The 2 x 2 rule, exact for polynomials of degree 3 in each coordinate.
#[must_use]
pub fn gauss2<S: Scalar>() -> [QuadraturePoint<S, 2>; 4] {
    gauss::tensor(&gauss::points2())
}

/// The 3 x 3 rule, exact for polynomials of degree 5 in each coordinate.
#[must_use]
pub fn gauss3<S: Scalar>() -> [QuadraturePoint<S, 2>; 9] {
    gauss::tensor(&gauss::points3())
}
