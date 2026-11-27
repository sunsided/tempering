//! The floating-point scalar used for energies, temperatures and log-probabilities.

use core::ops::{Add, Div, Mul, Neg, Sub};

use rand_core::Rng;

/// A real number type the annealer can compute acceptance probabilities with.
///
/// Implemented for `f32` and `f64`. Pick `f32` on targets without a double-precision
/// floating-point unit; pick `f64` when energies span many orders of magnitude.
///
/// Logarithms and exponentials are computed by the pure-Rust `libm` on every target, never by a platform
/// intrinsic, so the same inputs take the same code path everywhere.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Positive infinity.
    const INFINITY: Self;
    /// Negative infinity.
    const NEG_INFINITY: Self;

    /// Returns `true` if the value is NaN.
    #[must_use]
    fn is_nan(self) -> bool;

    /// Returns `true` if the value is neither NaN nor infinite.
    #[must_use]
    fn is_finite(self) -> bool;

    /// Returns the natural logarithm.
    #[must_use]
    fn ln(self) -> Self;

    /// Returns `e` raised to the power of `self`.
    #[must_use]
    fn exp(self) -> Self;

    /// Converts a step count to the nearest representable value.
    ///
    /// Counts above the mantissa width (2^24 for `f32`, 2^53 for `f64`) are rounded.
    #[must_use]
    fn from_count(count: u64) -> Self;

    /// Draws `u` uniformly from the half-open interval `(0, 1]` and returns `ln(u)`.
    ///
    /// The result is finite and never positive. Excluding zero keeps the logarithm finite;
    /// including one costs nothing because `ln(1) = 0` is a valid sample.
    ///
    /// Consumes exactly one `next_u32` (`f32`) or one `next_u64` (`f64`) from `rng`.
    #[must_use]
    fn ln_unit_sample<R: Rng + ?Sized>(rng: &mut R) -> Self;
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn ln(self) -> Self {
        libm::logf(self)
    }

    fn exp(self) -> Self {
        libm::expf(self)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "rounding large step counts is the documented behavior"
    )]
    fn from_count(count: u64) -> Self {
        count as Self
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is at most 2^24 and therefore exactly representable"
    )]
    fn ln_unit_sample<R: Rng + ?Sized>(rng: &mut R) -> Self {
        /// 2^-24, the spacing of the 24-bit samples.
        const SCALE: f32 = 1.0 / 16_777_216.0;
        let numerator = (rng.next_u32() >> 8) + 1;

        libm::logf(numerator as Self * SCALE)
    }
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn ln(self) -> Self {
        libm::log(self)
    }

    fn exp(self) -> Self {
        libm::exp(self)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "rounding large step counts is the documented behavior"
    )]
    fn from_count(count: u64) -> Self {
        count as Self
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is at most 2^53 and therefore exactly representable"
    )]
    fn ln_unit_sample<R: Rng + ?Sized>(rng: &mut R) -> Self {
        /// 2^-53, the spacing of the 53-bit samples.
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;
        let numerator = (rng.next_u64() >> 11) + 1;

        libm::log(numerator as Self * SCALE)
    }
}
