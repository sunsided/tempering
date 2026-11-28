//! Quadrature rules on the reference line, triangle, tetrahedron, square and cube.
//!
//! A rule is an array of [`QuadraturePoint`]s. Its weights sum to one, so the integral of a
//! function over an affine cell is the cell's measure times the weighted sum of the function
//! values at the mapped points:
//!
//! ```
//! use femto_core::element::{AffineCell, Tri3};
//! use femto_core::quadrature::triangle;
//!
//! let cell = Tri3::new([[0.0_f64, 0.0], [2.0, 0.0], [0.0, 2.0]])?;
//!
//! // The integral of x * y over the triangle is 2/3.
//! let mut integral = 0.0;
//! for point in triangle::degree2::<f64>() {
//!     let [x, y] = cell.map(point.position);
//!     integral += cell.measure() * point.weight * x * y;
//! }
//!
//! assert!((integral - 2.0 / 3.0).abs() < 1e-12);
//! # Ok::<(), femto_core::Error>(())
//! ```
//!
//! Rules are named after the highest polynomial degree they integrate exactly. They are
//! independent of elements and materials; any kernel that takes a rule accepts a slice of
//! points, so callers may bring their own.

pub mod cube;
mod gauss;
pub mod line;
pub mod square;
pub mod tetrahedron;
pub mod triangle;

use crate::Scalar;

/// One evaluation point of a quadrature rule on a reference domain of dimension `R`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadraturePoint<S, const R: usize> {
    /// Reference coordinates of the point.
    ///
    /// On a reference simplex ([`line`](mod@line), [`triangle`], [`tetrahedron`]) the first vertex is
    /// at the origin and vertex `i + 1` at the unit point of axis `i`, so all coordinates
    /// and their sum lie in `[0, 1]`. On the reference square and cube ([`square`],
    /// [`cube`]) every coordinate lies in `[-1, 1]`.
    pub position: [S; R],
    /// Share of the cell's measure attributed to this point. The weights of a rule sum to
    /// one. Rules with negative weights say so in their documentation.
    pub weight: S,
}

impl<S: Scalar, const R: usize> QuadraturePoint<S, R> {
    /// Creates a point from double-precision constants.
    #[must_use]
    pub fn from_f64(position: [f64; R], weight: f64) -> Self {
        Self {
            position: position.map(S::from_f64),
            weight: S::from_f64(weight),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{QuadraturePoint, cube, line, square, tetrahedron, triangle};
    use crate::testing::assert_close;

    /// Tolerance for sums of a handful of double-precision products.
    const TOLERANCE: f64 = 1e-14;

    /// Returns `n!` as a floating-point number.
    fn factorial(n: u32) -> f64 {
        (1..=n).map(f64::from).product()
    }

    /// Integrates the monomial with the given exponents over the reference simplex,
    /// normalized by the simplex's measure.
    fn integrate<const R: usize>(rule: &[QuadraturePoint<f64, R>], exponents: [u32; R]) -> f64 {
        rule.iter()
            .map(|point| {
                let value: f64 = point
                    .position
                    .iter()
                    .zip(exponents)
                    .map(|(&coordinate, exponent)| {
                        coordinate.powi(i32::try_from(exponent).unwrap())
                    })
                    .product();

                point.weight * value
            })
            .sum()
    }

    /// The exact normalized integral of a monomial over the reference simplex:
    /// `R! * prod(e_i!) / (R + sum(e_i))!`.
    fn exact<const R: usize>(exponents: [u32; R]) -> f64 {
        let dimension = u32::try_from(R).unwrap();
        let numerator: f64 = exponents.iter().map(|&e| factorial(e)).product();
        let total: u32 = exponents.iter().sum();

        factorial(dimension) * numerator / factorial(dimension + total)
    }

    /// Asserts that `rule` integrates every monomial up to total degree `degree` exactly.
    fn assert_exact_to_degree<const R: usize>(rule: &[QuadraturePoint<f64, R>], degree: u32) {
        let mut exponents = [0_u32; R];

        loop {
            if exponents.iter().sum::<u32>() <= degree {
                assert_close(integrate(rule, exponents), exact(exponents), TOLERANCE);
            }

            if !advance(&mut exponents, degree) {
                break;
            }
        }
    }

    /// Steps `exponents` to the next combination with every entry in `0..=limit`, like an
    /// odometer. Returns `false` once all combinations have been visited.
    fn advance<const R: usize>(exponents: &mut [u32; R], limit: u32) -> bool {
        for exponent in exponents.iter_mut() {
            if *exponent < limit {
                *exponent += 1;
                return true;
            }

            *exponent = 0;
        }

        false
    }

    /// Asserts that `rule` misses at least one monomial of total degree `degree`.
    fn assert_inexact_at_degree<const R: usize>(rule: &[QuadraturePoint<f64, R>], degree: u32) {
        let mut exponents = [0_u32; R];
        exponents[0] = degree;

        let error = (integrate(rule, exponents) - exact(exponents)).abs();

        assert!(
            error > 1e-6,
            "rule is unexpectedly exact at degree {degree}"
        );
    }

    /// Every line rule is exact up to its nominal degree and not beyond.
    #[test]
    fn line_rules_integrate_their_degree() {
        assert_exact_to_degree(&line::degree1::<f64>(), 1);
        assert_inexact_at_degree(&line::degree1::<f64>(), 2);
        assert_exact_to_degree(&line::degree3::<f64>(), 3);
        assert_inexact_at_degree(&line::degree3::<f64>(), 4);
        assert_exact_to_degree(&line::degree5::<f64>(), 5);
        assert_inexact_at_degree(&line::degree5::<f64>(), 6);
    }

    /// Every triangle rule is exact up to its nominal degree and not beyond.
    #[test]
    fn triangle_rules_integrate_their_degree() {
        assert_exact_to_degree(&triangle::degree1::<f64>(), 1);
        assert_inexact_at_degree(&triangle::degree1::<f64>(), 2);
        assert_exact_to_degree(&triangle::degree2::<f64>(), 2);
        assert_inexact_at_degree(&triangle::degree2::<f64>(), 3);
        assert_exact_to_degree(&triangle::degree4::<f64>(), 4);
        assert_inexact_at_degree(&triangle::degree4::<f64>(), 5);
    }

    /// Every tetrahedron rule is exact up to its nominal degree and not beyond.
    #[test]
    fn tetrahedron_rules_integrate_their_degree() {
        assert_exact_to_degree(&tetrahedron::degree1::<f64>(), 1);
        assert_inexact_at_degree(&tetrahedron::degree1::<f64>(), 2);
        assert_exact_to_degree(&tetrahedron::degree2::<f64>(), 2);
        assert_inexact_at_degree(&tetrahedron::degree2::<f64>(), 3);
        assert_exact_to_degree(&tetrahedron::degree3::<f64>(), 3);
        assert_inexact_at_degree(&tetrahedron::degree3::<f64>(), 4);
        assert_exact_to_degree(&tetrahedron::degree5::<f64>(), 5);
        assert_inexact_at_degree(&tetrahedron::degree5::<f64>(), 6);
    }

    /// The exact integral of `prod(x_i^e_i)` over `[-1, 1]^R`, normalized by `2^R`.
    fn exact_on_cube<const R: usize>(exponents: [u32; R]) -> f64 {
        exponents
            .iter()
            .map(|&e| {
                if e % 2 == 1 {
                    0.0
                } else {
                    1.0 / f64::from(e + 1)
                }
            })
            .product()
    }

    /// Asserts that a tensor rule integrates every monomial with all exponents up to
    /// `degree` exactly, and misses `x^(degree + 1)` when that power is even.
    fn assert_tensor_exact<const R: usize>(rule: &[QuadraturePoint<f64, R>], degree: u32) {
        let mut exponents = [0_u32; R];

        loop {
            assert_close(
                integrate(rule, exponents),
                exact_on_cube(exponents),
                TOLERANCE,
            );

            if !advance(&mut exponents, degree) {
                break;
            }
        }

        let mut beyond = [0_u32; R];
        beyond[0] = degree + 1;

        assert!((integrate(rule, beyond) - exact_on_cube(beyond)).abs() > 1e-6);
    }

    /// Every square and cube rule is exact up to degree `2k - 1` per coordinate.
    #[test]
    fn tensor_rules_integrate_their_degree() {
        assert_tensor_exact(&square::gauss1::<f64>(), 1);
        assert_tensor_exact(&square::gauss2::<f64>(), 3);
        assert_tensor_exact(&square::gauss3::<f64>(), 5);
        assert_tensor_exact(&cube::gauss1::<f64>(), 1);
        assert_tensor_exact(&cube::gauss2::<f64>(), 3);
        assert_tensor_exact(&cube::gauss3::<f64>(), 5);
    }

    /// Single-precision rules still sum to one within rounding.
    #[test]
    fn single_precision_weights_sum_to_one() {
        let sum: f32 = triangle::degree4::<f32>().iter().map(|p| p.weight).sum();

        assert_close(f64::from(sum), 1.0, 1e-6);
    }
}
