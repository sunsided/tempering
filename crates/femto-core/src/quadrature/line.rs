//! Gauss-Legendre rules on the reference line `[0, 1]`.
//!
//! Used for boundary integrals over the edges of two-dimensional meshes.

use super::QuadraturePoint;
use crate::Scalar;

/// Half the distance between the two points of [`degree3`]: `1 / (2 * sqrt(3))`.
const HALF_INV_SQRT3: f64 = 0.288_675_134_594_812_9;

/// Half the distance between the outer points of [`degree5`]: `sqrt(3 / 5) / 2`.
const HALF_SQRT_3_5: f64 = 0.387_298_334_620_741_7;

/// The midpoint rule: one point, exact for polynomials of degree 1.
#[must_use]
pub fn degree1<S: Scalar>() -> [QuadraturePoint<S, 1>; 1] {
    [QuadraturePoint::from_f64([0.5], 1.0)]
}

/// The two-point Gauss-Legendre rule, exact for polynomials of degree 3.
#[must_use]
pub fn degree3<S: Scalar>() -> [QuadraturePoint<S, 1>; 2] {
    [
        QuadraturePoint::from_f64([0.5 - HALF_INV_SQRT3], 0.5),
        QuadraturePoint::from_f64([0.5 + HALF_INV_SQRT3], 0.5),
    ]
}

/// The three-point Gauss-Legendre rule, exact for polynomials of degree 5.
#[must_use]
pub fn degree5<S: Scalar>() -> [QuadraturePoint<S, 1>; 3] {
    [
        QuadraturePoint::from_f64([0.5 - HALF_SQRT_3_5], 5.0 / 18.0),
        QuadraturePoint::from_f64([0.5], 4.0 / 9.0),
        QuadraturePoint::from_f64([0.5 + HALF_SQRT_3_5], 5.0 / 18.0),
    ]
}
