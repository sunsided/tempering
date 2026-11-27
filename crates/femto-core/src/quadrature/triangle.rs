//! Symmetric rules on the reference triangle with vertices `(0, 0)`, `(1, 0)` and `(0, 1)`.
//!
//! All weights are positive and all points lie strictly inside the triangle.

use super::QuadraturePoint;
use crate::Scalar;

/// The centroid rule: one point, exact for polynomials of degree 1.
#[must_use]
pub fn degree1<S: Scalar>() -> [QuadraturePoint<S, 2>; 1] {
    [QuadraturePoint::from_f64([1.0 / 3.0, 1.0 / 3.0], 1.0)]
}

/// The three-point interior rule, exact for polynomials of degree 2.
#[must_use]
pub fn degree2<S: Scalar>() -> [QuadraturePoint<S, 2>; 3] {
    let near = 1.0 / 6.0;
    let far = 2.0 / 3.0;
    let weight = 1.0 / 3.0;

    [
        QuadraturePoint::from_f64([near, near], weight),
        QuadraturePoint::from_f64([far, near], weight),
        QuadraturePoint::from_f64([near, far], weight),
    ]
}

/// The six-point rule of Dunavant, exact for polynomials of degree 4.
///
/// D. A. Dunavant, "High degree efficient symmetrical Gaussian quadrature rules for the
/// triangle", International Journal for Numerical Methods in Engineering 21 (1985).
#[must_use]
pub fn degree4<S: Scalar>() -> [QuadraturePoint<S, 2>; 6] {
    let [first, second, third] = orbit(0.445_948_490_915_965, 0.223_381_589_678_011);
    let [fourth, fifth, sixth] = orbit(0.091_576_213_509_771, 0.109_951_743_655_322);

    [first, second, third, fourth, fifth, sixth]
}

/// Returns the three points whose barycentric coordinates are the permutations of
/// `(a, a, 1 - 2a)`, each with the given weight.
fn orbit<S: Scalar>(a: f64, weight: f64) -> [QuadraturePoint<S, 2>; 3] {
    let b = 1.0 - 2.0 * a;

    [
        QuadraturePoint::from_f64([a, a], weight),
        QuadraturePoint::from_f64([b, a], weight),
        QuadraturePoint::from_f64([a, b], weight),
    ]
}
