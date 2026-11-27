//! The floating-point operations continuous moves and samplers need beyond [`Real`].

use rand_core::Rng;
use temper_san::Real;

/// A floating-point coordinate type: [`f32`] or [`f64`].
///
/// Extends [`Real`] with the functions that sampling step sizes needs. All of them come
/// from the pure-Rust `libm` on every target, so a continuous run draws the same steps on
/// a desktop and on a microcontroller.
pub trait Float: Real + core::fmt::Debug {
    /// π.
    const PI: Self;

    /// Two, used often enough in the samplers to be a constant.
    const TWO: Self;

    /// One half.
    const HALF: Self;

    /// Converts a constant written as `f64`, rounding to the nearest value of `Self`.
    #[must_use]
    fn from_f64(value: f64) -> Self;

    /// Returns the value as `f64`, exactly.
    #[must_use]
    fn to_f64(self) -> f64;

    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;

    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Sine of an angle in radians.
    #[must_use]
    fn sin(self) -> Self;

    /// Cosine of an angle in radians.
    #[must_use]
    fn cos(self) -> Self;

    /// Tangent of an angle in radians.
    #[must_use]
    fn tan(self) -> Self;

    /// `self` raised to the power `exponent`.
    #[must_use]
    fn powf(self, exponent: Self) -> Self;

    /// Natural logarithm of the absolute value of the gamma function.
    #[must_use]
    fn ln_gamma(self) -> Self;

    /// Hyperbolic tangent.
    #[must_use]
    fn tanh(self) -> Self;

    /// Largest integer value not above `self`.
    #[must_use]
    fn floor(self) -> Self;

    /// Draws a uniform sample from the half-open interval `[0, 1)`, from one word.
    fn unit<R: Rng + ?Sized>(rng: &mut R) -> Self;

    /// Draws a uniform sample from the open interval `(0, 1)`, from one word.
    ///
    /// Never zero, so its logarithm is finite.
    fn open_unit<R: Rng + ?Sized>(rng: &mut R) -> Self;

    /// Draws a standard normal sample by the Box-Muller transform, from two words.
    ///
    /// Only the cosine branch is used; the sine branch is discarded so that a generator
    /// keeps no state between draws.
    fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let radius = (-Self::TWO * Self::open_unit(rng).ln()).sqrt();
        let angle = Self::TWO * Self::PI * Self::unit(rng);

        radius * angle.cos()
    }

    /// Draws a standard Cauchy sample by inverting its distribution function, from one word.
    fn standard_cauchy<R: Rng + ?Sized>(rng: &mut R) -> Self {
        (Self::PI * (Self::open_unit(rng) - Self::HALF)).tan()
    }
}

impl Float for f32 {
    const PI: Self = core::f32::consts::PI;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounding a constant to the nearest f32 is the documented behavior"
    )]
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn abs(self) -> Self {
        libm::fabsf(self)
    }

    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }

    fn sin(self) -> Self {
        libm::sinf(self)
    }

    fn cos(self) -> Self {
        libm::cosf(self)
    }

    fn tan(self) -> Self {
        libm::tanf(self)
    }

    fn powf(self, exponent: Self) -> Self {
        libm::powf(self, exponent)
    }

    fn ln_gamma(self) -> Self {
        libm::lgammaf(self)
    }

    fn tanh(self) -> Self {
        libm::tanhf(self)
    }

    fn floor(self) -> Self {
        libm::floorf(self)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is below 2^24 and therefore exactly representable"
    )]
    fn unit<R: Rng + ?Sized>(rng: &mut R) -> Self {
        const SCALE: f32 = 1.0 / 16_777_216.0;

        (rng.next_u32() >> 8) as Self * SCALE
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is an odd number below 2^24 and therefore exactly representable"
    )]
    fn open_unit<R: Rng + ?Sized>(rng: &mut R) -> Self {
        const SCALE: f32 = 1.0 / 16_777_216.0;

        ((rng.next_u32() >> 9) * 2 + 1) as Self * SCALE
    }
}

impl Float for f64 {
    const PI: Self = core::f64::consts::PI;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn abs(self) -> Self {
        libm::fabs(self)
    }

    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }

    fn sin(self) -> Self {
        libm::sin(self)
    }

    fn cos(self) -> Self {
        libm::cos(self)
    }

    fn tan(self) -> Self {
        libm::tan(self)
    }

    fn powf(self, exponent: Self) -> Self {
        libm::pow(self, exponent)
    }

    fn ln_gamma(self) -> Self {
        libm::lgamma(self)
    }

    fn tanh(self) -> Self {
        libm::tanh(self)
    }

    fn floor(self) -> Self {
        libm::floor(self)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is below 2^53 and therefore exactly representable"
    )]
    fn unit<R: Rng + ?Sized>(rng: &mut R) -> Self {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;

        (rng.next_u64() >> 11) as Self * SCALE
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is an odd number below 2^53 and therefore exactly representable"
    )]
    fn open_unit<R: Rng + ?Sized>(rng: &mut R) -> Self {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;

        ((rng.next_u64() >> 12) * 2 + 1) as Self * SCALE
    }
}

#[cfg(test)]
mod tests {
    use temper_san::rng::SplitMix64;

    use super::Float;

    /// Unit samples stay in their intervals, and open ones are never zero.
    #[test]
    fn unit_samples_stay_in_range() {
        let mut rng = SplitMix64::new(4);

        for _ in 0..10_000 {
            let closed = f64::unit(&mut rng);
            let open = f32::open_unit(&mut rng);

            assert!((0.0..1.0).contains(&closed));
            assert!(open > 0.0 && open < 1.0);
        }
    }

    /// The normal sampler has roughly zero mean and unit variance.
    #[test]
    fn normal_samples_have_unit_variance() {
        let mut rng = SplitMix64::new(5);
        let samples = 20_000;
        let (mut sum, mut squares) = (0.0, 0.0);

        for _ in 0..samples {
            let value = f64::standard_normal(&mut rng);
            sum += value;
            squares += value * value;
        }

        let mean = sum / f64::from(samples);
        let variance = squares / f64::from(samples) - mean * mean;

        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((variance - 1.0).abs() < 0.05, "variance {variance}");
    }

    /// Half of all Cauchy samples lie within one unit of zero.
    #[test]
    fn cauchy_quartiles_are_at_one() {
        let mut rng = SplitMix64::new(6);
        let inside = (0..20_000)
            .filter(|_| f64::standard_cauchy(&mut rng).abs() < 1.0)
            .count();

        assert!((9_500..10_500).contains(&inside), "inside {inside}");
    }
}
