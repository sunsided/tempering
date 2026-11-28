//! The Metropolis acceptance rule in integer arithmetic.
//!
//! This is the counterpart of [`log_acceptance`](crate::log_acceptance) and
//! [`decide`](crate::decide) for integer energies. It contains no floating-point operation
//! and no division, so a program that anneals integer energies links no software
//! floating-point routines on a core without a floating-point unit.
//!
//! # How the test works
//!
//! A worsening move with energy change `delta > 0` is accepted at temperature `T` with
//! probability `exp(-delta / T)`. With `u` uniform in `(0, 1]` that is the event
//!
//! ```text
//! u < exp(-delta / T)   ⇔   delta < T · (-ln u)
//! ```
//!
//! The right-hand form needs a product instead of a quotient. `-ln u` comes from a table of
//! binary logarithms: `u = n / 2^31` for a random integer `n`, so
//! `-ln u = ln 2 · (31 - log2 n)`.
//!
//! [`accept_integer`] is the rule for symmetric proposal kernels.
//! [`accept_integer_hastings`] adds the correction for asymmetric ones.

mod hastings;
#[cfg(kani)]
mod proofs;

pub use hastings::accept_integer_hastings;

use rand_core::Rng;

use crate::FixedTemperature;

/// Number of table segments the interval `[1, 2)` is divided into.
const SEGMENTS: usize = 64;

/// `log2(1 + i / 64) · 2^16` for `i` in `0..=64`, rounded to nearest.
///
/// Built at compile time by [`build_log2_table`], so the source contains no magic numbers
/// and the table costs 260 bytes of read-only memory.
const LOG2_TABLE: [u32; SEGMENTS + 1] = build_log2_table();

/// `ln 2 · 2^32`, rounded to nearest.
const LN_2_Q32: u64 = 2_977_044_472;

/// Number of random bits a sample uses; `u` is a multiple of `2^-31`.
const SAMPLE_BITS: u32 = 31;

/// Decides acceptance of a move with integer energy change `delta` at `temperature`.
///
/// Returns `true` with probability `min(1, exp(-delta / temperature))`. The probability is
/// approximated: the sampled `-ln u` is within `2^-13` of its exact value, see
/// [`neg_ln_unit_sample`], which shifts the acceptance probability of a single decision by a
/// relative `2^-13` at most.
///
/// The decision is a pure function of the arguments and the one random word, computed with
/// integer operations only. It is therefore bit-identical on every target.
///
/// # Random number consumption
///
/// This is part of the reproducibility contract:
///
/// - `delta <= 0`: accepted, nothing is drawn.
/// - `delta > 0` at a temperature of zero: rejected, nothing is drawn.
/// - otherwise: exactly one `next_u32` is drawn.
///
/// # Examples
///
/// ```
/// use temper_san::{FixedTemperature, accept_integer};
/// # use rand_core::TryRng;
/// # /// A generator that must not be asked for anything.
/// # struct Unused;
/// # impl TryRng for Unused {
/// #     type Error = core::convert::Infallible;
/// #     fn try_next_u32(&mut self) -> Result<u32, Self::Error> { unreachable!() }
/// #     fn try_next_u64(&mut self) -> Result<u64, Self::Error> { unreachable!() }
/// #     fn try_fill_bytes(&mut self, _: &mut [u8]) -> Result<(), Self::Error> { unreachable!() }
/// # }
/// # let mut rng = Unused;
///
/// // Improving moves are always accepted; at zero temperature nothing else is.
/// assert!(accept_integer(-4, FixedTemperature::from_integer(10), &mut rng));
/// assert!(!accept_integer(1, FixedTemperature::ZERO, &mut rng));
/// ```
pub fn accept_integer<R: Rng + ?Sized>(
    delta: i64,
    temperature: FixedTemperature,
    rng: &mut R,
) -> bool {
    let Ok(worsening) = u64::try_from(delta) else {
        return true;
    };

    if worsening == 0 {
        return true;
    }

    if temperature.is_zero() {
        return false;
    }

    below_threshold(worsening, temperature, neg_ln_unit_sample(rng))
}

/// Returns `true` if `delta < temperature · sample`, with `sample` in units of `2^-16`.
///
/// The product has 32 fractional bits. It is compared without rounding: its integer part
/// against `delta`, and on a tie its fractional part against zero.
const fn below_threshold(delta: u64, temperature: FixedTemperature, sample: u32) -> bool {
    let sample = sample as u64;
    let bits = temperature.to_bits();
    let low = (bits & 0xFFFF_FFFF) * sample;
    let whole = (bits >> 32) * sample + (low >> 32);
    let has_fraction = low & 0xFFFF_FFFF != 0;

    delta < whole || (delta == whole && has_fraction)
}

/// Draws `u` uniformly from `(0, 1]` and returns `-ln u` in units of `2^-16`.
///
/// `u = n / 2^31` with `n` taken from the upper 31 bits of one `next_u32`. The result lies
/// in `[0, 31 · ln 2]`, so it is below `2^21`, and it is within `2^-13` of the exact value:
/// interpolation and rounding put `log2 n` at most `6 · 10^-5` below its exact value.
pub(crate) fn neg_ln_unit_sample<R: Rng + ?Sized>(rng: &mut R) -> u32 {
    let numerator = (rng.next_u32() >> (u32::BITS - SAMPLE_BITS)) + 1;
    let deficit = (SAMPLE_BITS << 16) - log2_q16(numerator);

    times_ln_2(deficit)
}

/// Returns `log2(value) · 2^16` for `value` in `1..=2^31`, by table lookup.
///
/// The exponent is the position of the highest set bit. The fraction interpolates linearly
/// between the two table entries around the mantissa; because the logarithm is concave the
/// result exceeds the exact value by no more than the rounding of a table entry. Powers of
/// two are exact.
///
/// A `value` of zero is treated like one.
const fn log2_q16(value: u32) -> u32 {
    let value = if value == 0 { 1 } else { value };
    let shift = value.leading_zeros();
    let exponent = (u32::BITS - 1) - shift;
    let mantissa = value << shift;

    let segment = ((mantissa >> 25) as usize) % SEGMENTS;
    let position = (mantissa >> 9) & 0xFFFF;
    let lower = LOG2_TABLE[segment];
    let rise = LOG2_TABLE[segment + 1] - lower;

    (exponent << 16) + lower + ((rise * position) >> 16)
}

/// Returns `ln(numerator / denominator) · 2^16` for non-zero arguments, rounded toward zero.
///
/// The difference of two table logarithms, scaled by `ln 2`. Each logarithm is at most
/// `6 · 10^-5` below its exact value, so the result is within `10^-4` of the exact one.
/// Swapping the arguments negates the result exactly.
pub(crate) const fn ln_ratio_q16(numerator: u32, denominator: u32) -> i32 {
    let upper = log2_q16(numerator);
    let lower = log2_q16(denominator);

    if upper >= lower {
        signed(times_ln_2(upper - lower))
    } else {
        -signed(times_ln_2(lower - upper))
    }
}

/// Reinterprets a value below `2^31` as a signed integer.
#[expect(
    clippy::cast_possible_wrap,
    reason = "callers pass logarithms of 32-bit ratios, which are below 2^22"
)]
const fn signed(value: u32) -> i32 {
    value as i32
}

/// Returns `value · ln 2`, rounded down, for a `value` below `2^22`.
///
/// Larger values would still be handled correctly; the bound is what callers pass and what
/// keeps the result far away from the sign bit.
const fn times_ln_2(value: u32) -> u32 {
    ((value as u64 * LN_2_Q32) >> 32) as u32
}

/// Computes [`LOG2_TABLE`] at compile time.
const fn build_log2_table() -> [u32; SEGMENTS + 1] {
    let mut table = [0; SEGMENTS + 1];
    let mut index = 0;

    while index < SEGMENTS {
        table[index] = log2_of_segment_start(index as u128);
        index += 1;
    }

    table[SEGMENTS] = 1 << 16;

    table
}

/// Returns `log2(1 + index / 64) · 2^16`, rounded to nearest, for `index` below 64.
///
/// Uses the digit-by-digit method: squaring a value in `[1, 2)` doubles its logarithm, and
/// whether the square reaches two is the next binary digit. Runs in the compiler only, which
/// is why it can afford 128-bit arithmetic.
const fn log2_of_segment_start(index: u128) -> u32 {
    /// Number of binary digits computed; eight more than are kept, for correct rounding.
    const DIGITS: u32 = 24;
    /// The value two with 62 fractional bits.
    const TWO: u128 = 2 << 62;

    let mut value = (SEGMENTS as u128 + index) << 56;
    let mut digits = 0_u32;
    let mut produced = 0;

    while produced < DIGITS {
        value = (value * value) >> 62;
        digits <<= 1;

        if value >= TWO {
            value >>= 1;
            digits |= 1;
        }

        produced += 1;
    }

    (digits + (1 << 7)) >> 8
}

#[cfg(test)]
pub(crate) mod tests {
    use core::convert::Infallible;

    use rand_core::TryRng;

    use super::{
        LN_2_Q32, LOG2_TABLE, SEGMENTS, accept_integer, below_threshold, log2_q16,
        neg_ln_unit_sample,
    };
    use crate::FixedTemperature;

    /// A generator that returns one fixed 32-bit word and counts how often it was asked.
    pub(crate) struct Fixed {
        /// The value returned by every draw.
        word: u32,
        /// Number of draws so far.
        pub(crate) draws: u32,
    }

    impl Fixed {
        /// Creates a generator that always returns `word`.
        pub(crate) fn new(word: u32) -> Self {
            Self { word, draws: 0 }
        }
    }

    impl TryRng for Fixed {
        type Error = Infallible;

        fn try_next_u32(&mut self) -> Result<u32, Infallible> {
            self.draws += 1;

            Ok(self.word)
        }

        fn try_next_u64(&mut self) -> Result<u64, Infallible> {
            self.draws += 1;

            Ok(u64::from(self.word))
        }

        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
            dst.fill(0);

            Ok(())
        }
    }

    /// Converts a value in units of `2^-16` to a float.
    fn from_q16(value: u32) -> f64 {
        f64::from(value) / 65_536.0
    }

    /// The compile-time table equals the rounded floating-point logarithm in every entry.
    #[test]
    fn table_matches_the_floating_point_logarithm() {
        for (index, &entry) in (0_u32..).zip(&LOG2_TABLE) {
            let exact = (1.0 + f64::from(index) / 64.0).log2() * 65_536.0;

            assert!((f64::from(entry) - exact).abs() <= 0.5, "entry {index}");
        }

        assert_eq!(LOG2_TABLE.len(), SEGMENTS + 1);
    }

    /// The scaled constant is the nearest integer to `ln 2 · 2^32`.
    #[test]
    fn ln_2_constant_is_correctly_rounded() {
        let exact = core::f64::consts::LN_2 * 4_294_967_296.0;

        assert!((exact - 2_977_044_472.0).abs() <= 0.5);
        assert_eq!(LN_2_Q32, 2_977_044_472);
    }

    /// Powers of two have an exact logarithm.
    #[test]
    fn log2_is_exact_for_powers_of_two() {
        for exponent in 0..=31_u32 {
            assert_eq!(log2_q16(1 << exponent), exponent << 16);
        }
    }

    /// The interpolated logarithm never exceeds the exact one and stays within the bound.
    #[test]
    fn log2_stays_within_the_documented_error() {
        let mut value = 1_u32;

        while value < 1 << 31 {
            let exact = f64::from(value).log2();
            let error = exact - from_q16(log2_q16(value));

            assert!((-8.0e-6..=6.0e-5).contains(&error), "{value}: {error}");
            value += value / 37 + 1;
        }
    }

    /// The sampled negative logarithm is within `2^-13` of the exact value.
    #[test]
    fn sample_stays_within_the_documented_error() {
        for word in [0, 1, 2, 77, 0x1234_5678, 0x8000_0000, 0xDEAD_BEEF, u32::MAX] {
            let numerator = f64::from((word >> 1) + 1);
            let exact = -(numerator / 2_147_483_648.0).ln();
            let sampled = from_q16(neg_ln_unit_sample(&mut Fixed::new(word)));

            assert!((sampled - exact).abs() < 1.0 / 8_192.0, "{word:#x}");
        }

        assert_eq!(neg_ln_unit_sample(&mut Fixed::new(u32::MAX)), 0);
    }

    /// The threshold comparison is strict and respects the fractional part of the product.
    #[test]
    fn threshold_comparison_is_strict() {
        let half = FixedTemperature::from_bits(1 << 15);
        let two = FixedTemperature::from_integer(2);

        // 2 · 3.0 = 6: five is below, six is not.
        assert!(below_threshold(5, two, 3 << 16));
        assert!(!below_threshold(6, two, 3 << 16));

        // 0.5 · 3.0 = 1.5: one is below, two is not.
        assert!(below_threshold(1, half, 3 << 16));
        assert!(!below_threshold(2, half, 3 << 16));
    }

    /// Certain outcomes do not consume randomness; open ones consume exactly one word.
    #[test]
    fn draws_only_when_the_outcome_is_open() {
        let mut rng = Fixed::new(0);
        let warm = FixedTemperature::from_integer(10);

        assert!(accept_integer(0, warm, &mut rng));
        assert!(accept_integer(i64::MIN, warm, &mut rng));
        assert!(!accept_integer(1, FixedTemperature::ZERO, &mut rng));
        assert_eq!(rng.draws, 0);

        let _ = accept_integer(1, warm, &mut rng);
        assert_eq!(rng.draws, 1);
    }

    /// A sample near zero accepts a worsening move; a sample of one rejects every one.
    #[test]
    fn compares_the_sample_against_the_boltzmann_factor() {
        let warm = FixedTemperature::from_integer(10);

        // u = 2^-31: -ln u is about 21.5, so the threshold is about 215.
        assert!(accept_integer(214, warm, &mut Fixed::new(0)));
        assert!(!accept_integer(215, warm, &mut Fixed::new(0)));

        // u = 1: -ln u is zero, nothing that worsens is accepted.
        assert!(!accept_integer(1, warm, &mut Fixed::new(u32::MAX)));
        assert!(!accept_integer(i64::MAX, warm, &mut Fixed::new(0)));
    }

    /// Over many samples the acceptance rate matches the Boltzmann factor.
    #[test]
    fn acceptance_rate_matches_the_boltzmann_factor() {
        /// Number of evenly spaced random words tried.
        const SAMPLES: u32 = 1 << 16;
        let temperature = FixedTemperature::from_f64(3.5).unwrap();

        for delta in [1_i64, 2, 5, 12] {
            let accepted = (0..SAMPLES)
                .filter(|&index| accept_integer(delta, temperature, &mut Fixed::new(index << 16)))
                .count();

            #[expect(
                clippy::cast_precision_loss,
                reason = "small integers, exactly representable"
            )]
            let expected = (-(delta as f64) / 3.5).exp();
            #[expect(
                clippy::cast_precision_loss,
                reason = "counts up to 2^16, exactly representable"
            )]
            let rate = accepted as f64 / f64::from(SAMPLES);

            assert!((rate - expected).abs() < 1.0e-4, "delta {delta}: {rate}");
        }
    }
}
