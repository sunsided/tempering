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

/// The fourteen-point rule with positive weights, exact for polynomials of degree 5.
///
/// It has two orbits `(a, a, a, 1 - 3a)` of four points each and one orbit
/// `(c, c, 1/2 - c, 1/2 - c)` of six points. P. Keast, "Moderate-degree tetrahedral
/// quadrature formulas", Computer Methods in Applied Mechanics and Engineering 55 (1986);
/// the constants were re-derived from the moment equations to full double precision.
#[must_use]
pub fn degree5<S: Scalar>() -> [QuadraturePoint<S, 3>; 14] {
    let [p0, p1, p2, p3] = orbit(
        0.092_735_250_310_891_5,
        0.721_794_249_067_325_5,
        0.073_493_043_116_362_3,
    );
    let [p4, p5, p6, p7] = orbit(
        0.310_885_919_263_300_2,
        0.067_342_242_210_099_4,
        0.112_687_925_718_016_5,
    );
    let [p8, p9, p10, p11, p12, p13] = pairs(0.454_496_295_874_351_5, 0.042_546_020_777_080_9);

    [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13]
}

/// Returns the six points whose barycentric coordinates are the permutations of
/// `(c, c, 1/2 - c, 1/2 - c)`, each with the given weight.
fn pairs<S: Scalar>(c: f64, weight: f64) -> [QuadraturePoint<S, 3>; 6] {
    let d = 0.5 - c;

    [
        QuadraturePoint::from_f64([c, d, d], weight),
        QuadraturePoint::from_f64([d, c, d], weight),
        QuadraturePoint::from_f64([d, d, c], weight),
        QuadraturePoint::from_f64([c, c, d], weight),
        QuadraturePoint::from_f64([c, d, c], weight),
        QuadraturePoint::from_f64([d, c, c], weight),
    ]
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
