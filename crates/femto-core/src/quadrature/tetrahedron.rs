//! Symmetric rules on the reference tetrahedron with vertices at the origin and the three
//! unit points.

use super::QuadraturePoint;
use crate::Scalar;

/// The centroid rule: one point, exact for polynomials of degree 1.
#[must_use]
pub fn degree1<S: Scalar>() -> [QuadraturePoint<S, 3>; 1] {
    [QuadraturePoint::from_f64([0.25, 0.25, 0.25], 1.0)]
}

/// The four-point interior rule, exact for polynomials of degree 2.
///
/// The points have the barycentric coordinates `(a, a, a, b)` and permutations, with
/// `a = (5 - sqrt(5)) / 20` and `b = (5 + 3 sqrt(5)) / 20`.
#[must_use]
pub fn degree2<S: Scalar>() -> [QuadraturePoint<S, 3>; 4] {
    orbit(0.138_196_601_125_010_5, 0.585_410_196_624_968_5, 0.25)
}

/// The five-point rule of Keast, exact for polynomials of degree 3.
///
/// The weight of the centroid is negative (`-4/5`). Sums of positive integrands can lose
/// accuracy to cancellation; prefer [`degree2`] where degree 2 is enough.
#[must_use]
pub fn degree3<S: Scalar>() -> [QuadraturePoint<S, 3>; 5] {
    let [first, second, third, fourth] = orbit(1.0 / 6.0, 0.5, 9.0 / 20.0);
    let centroid = QuadraturePoint::from_f64([0.25, 0.25, 0.25], -4.0 / 5.0);

    [centroid, first, second, third, fourth]
}

/// Returns the four points whose barycentric coordinates are the permutations of
/// `(a, a, a, b)`, each with the given weight.
fn orbit<S: Scalar>(a: f64, b: f64, weight: f64) -> [QuadraturePoint<S, 3>; 4] {
    [
        QuadraturePoint::from_f64([a, a, a], weight),
        QuadraturePoint::from_f64([b, a, a], weight),
        QuadraturePoint::from_f64([a, b, a], weight),
        QuadraturePoint::from_f64([a, a, b], weight),
    ]
}
