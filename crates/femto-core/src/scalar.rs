//! The floating-point scalar all finite element code is generic over.

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A real number type the finite element kernels compute with.
///
/// Implemented for `f32` and `f64`. Pick `f32` on targets without a double-precision
/// floating-point unit and for game-sized meshes; pick `f64` for convergence studies and
/// stiff or badly scaled problems.
///
/// Square roots come from the pure-Rust `libm` on every target, never from a platform
/// intrinsic, so the same inputs take the same code path everywhere.
pub trait Scalar:
    Copy
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// The distance between one and the next larger representable number.
    const EPSILON: Self;

    /// Converts a constant to the nearest representable value.
    ///
    /// Used for the numeric constants of quadrature rules and formulas. Values outside the
    /// range of `f32` become infinite.
    #[must_use]
    fn from_f64(value: f64) -> Self;

    /// Widens the value to `f64` without loss.
    #[must_use]
    fn to_f64(self) -> f64;

    /// Returns the non-negative square root, or NaN for a negative number.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Returns the natural logarithm, NaN for a negative number and negative infinity for
    /// zero.
    #[must_use]
    fn ln(self) -> Self;

    /// Returns the absolute value.
    #[must_use]
    fn abs(self) -> Self;

    /// Returns `true` if the value is neither NaN nor infinite.
    #[must_use]
    fn is_finite(self) -> bool;

    /// Returns the larger of two values. If one is NaN, the other is returned.
    #[must_use]
    fn max(self, other: Self) -> Self;
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = Self::EPSILON;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounding a constant to single precision is the purpose of this conversion"
    )]
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }

    fn ln(self) -> Self {
        libm::logf(self)
    }

    fn abs(self) -> Self {
        libm::fabsf(self)
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn max(self, other: Self) -> Self {
        self.max(other)
    }
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = Self::EPSILON;

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }

    fn ln(self) -> Self {
        libm::log(self)
    }

    fn abs(self) -> Self {
        libm::fabs(self)
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn max(self, other: Self) -> Self {
        self.max(other)
    }
}

#[cfg(test)]
mod tests {
    use super::Scalar;

    /// Constants round to the nearest value of the target type.
    #[test]
    fn constants_round_to_nearest() {
        assert_eq!(<f32 as Scalar>::from_f64(0.1).to_bits(), 0.1_f32.to_bits());
        assert_eq!(<f64 as Scalar>::from_f64(0.1).to_bits(), 0.1_f64.to_bits());
    }

    /// Square roots of perfect squares are exact in both precisions.
    #[test]
    fn square_roots_of_perfect_squares_are_exact() {
        assert_eq!(Scalar::sqrt(9.0_f32).to_bits(), 3.0_f32.to_bits());
        assert_eq!(Scalar::sqrt(9.0_f64).to_bits(), 3.0_f64.to_bits());
        assert!(Scalar::sqrt(-1.0_f64).is_nan());
        assert_eq!(Scalar::ln(1.0_f32).to_bits(), 0.0_f32.to_bits());
        assert_eq!(Scalar::ln(1.0_f64).to_bits(), 0.0_f64.to_bits());
    }

    /// The maximum ignores a NaN operand.
    #[test]
    fn max_ignores_nan() {
        assert_eq!(Scalar::max(f64::NAN, 2.0).to_bits(), 2.0_f64.to_bits());
        assert_eq!(Scalar::abs(-2.5_f32).to_bits(), 2.5_f32.to_bits());
    }
}
