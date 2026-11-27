//! The floating-point scalar the gradient code is generic over.

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A real number type that gradients, finite differences and L-BFGS compute with.
///
/// Implemented for `f32` and `f64`. Square roots come from the pure-Rust `libm` on every
/// target, so the same inputs take the same code path on a desktop and on a microcontroller.
///
/// The trait is deliberately small. `temper-san` (`Real`) and `femto-core` (`Scalar`) have
/// their own float traits with the same two implementations; this crate depends on
/// neither, so that refining an annealed state does not pull in the finite element stack
/// and differentiating a finite element energy does not pull in the annealer.
pub trait Float:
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
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// The distance between one and the next larger representable number.
    const EPSILON: Self;
    /// The smallest positive normal number.
    const MIN_POSITIVE: Self;
    /// Not a number: what a function returns where it cannot be evaluated.
    const NAN: Self;

    /// Converts a constant to the nearest representable value.
    #[must_use]
    fn from_f64(value: f64) -> Self;

    /// Returns the non-negative square root, or NaN for a negative number.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Returns the absolute value.
    #[must_use]
    fn abs(self) -> Self;

    /// Returns `true` if the value is neither NaN nor infinite.
    #[must_use]
    fn is_finite(self) -> bool;

    /// Returns the cube root.
    #[must_use]
    fn cbrt(self) -> Self;

    /// Returns the larger of two values. If one is NaN, the other is returned.
    #[must_use]
    fn max(self, other: Self) -> Self;

    /// Returns the smaller of two values. If one is NaN, the other is returned.
    #[must_use]
    fn min(self, other: Self) -> Self;
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = Self::EPSILON;
    const MIN_POSITIVE: Self = Self::MIN_POSITIVE;
    const NAN: Self = Self::NAN;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounding a constant to single precision is the purpose of this conversion"
    )]
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }

    fn abs(self) -> Self {
        libm::fabsf(self)
    }

    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }

    fn cbrt(self) -> Self {
        libm::cbrtf(self)
    }

    fn max(self, other: Self) -> Self {
        libm::fmaxf(self, other)
    }

    fn min(self, other: Self) -> Self {
        libm::fminf(self, other)
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = Self::EPSILON;
    const MIN_POSITIVE: Self = Self::MIN_POSITIVE;
    const NAN: Self = Self::NAN;

    fn from_f64(value: f64) -> Self {
        value
    }

    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }

    fn abs(self) -> Self {
        libm::fabs(self)
    }

    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }

    fn cbrt(self) -> Self {
        libm::cbrt(self)
    }

    fn max(self, other: Self) -> Self {
        libm::fmax(self, other)
    }

    fn min(self, other: Self) -> Self {
        libm::fmin(self, other)
    }
}

#[cfg(test)]
mod tests {
    use super::Float;

    /// `max` and `min` ignore a NaN operand on either side.
    #[test]
    fn extremes_skip_nan() {
        assert_eq!(Float::max(f64::NAN, 1.0), 1.0);
        assert_eq!(Float::max(1.0, f64::NAN), 1.0);
        assert_eq!(Float::min(f64::NAN, -1.0), -1.0);
        assert_eq!(Float::min(-1.0_f32, f32::NAN), -1.0);
    }

    /// The `libm` routines agree with the obvious values.
    #[test]
    fn libm_routines() {
        assert_eq!(Float::sqrt(9.0_f64), 3.0);
        assert_eq!(Float::abs(-2.5_f32), 2.5);
        assert_eq!(Float::cbrt(27.0_f64), 3.0);
    }
}
