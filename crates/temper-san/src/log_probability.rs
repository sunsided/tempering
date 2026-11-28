//! The fixed-point log-probability of the integer annealing path.

use core::num::NonZeroU32;

use crate::Error;
use crate::integer::ln_ratio_q16;

/// The natural logarithm of a proposal probability in fixed point, for integer energies.
///
/// The value is a signed 32-bit integer with [`FRACTION_BITS`](Self::FRACTION_BITS)
/// fractional bits, so one unit of the raw value is `1 / 65536` of a nat and the range is
/// about ±32768 nats. One raw value is set aside as [`NEVER`](Self::NEVER), the logarithm of
/// a probability of zero.
///
/// This is what an asymmetric proposal for an `i32` or `i64` energy reports in
/// [`Proposed`](crate::Proposed). Only the difference between the reverse and the forward
/// value enters the acceptance rule, see
/// [`accept_integer_hastings`](crate::accept_integer_hastings), so probability densities and
/// unnormalized weights work as long as both directions use the same normalization.
///
/// # Without floating point
///
/// Most asymmetric kernels pick among a countable number of candidates, so their
/// probabilities are ratios of small integers. [`from_ratio`](Self::from_ratio) takes the
/// logarithm of such a ratio with integer operations only. [`from_f64`](Self::from_f64) is a
/// `const fn` for values that are known when the program is compiled.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroU32;
/// use temper_san::FixedLogProbability;
///
/// // One of four candidates, chosen uniformly: ln(1/4).
/// let four = NonZeroU32::new(4).expect("four is not zero");
/// let quarter = FixedLogProbability::from_ratio(1, four);
///
/// // -1.38629 nats in units of 1/65536.
/// assert_eq!(quarter.to_bits(), -90_852);
/// assert_eq!(FixedLogProbability::from_ratio(0, four), FixedLogProbability::NEVER);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct FixedLogProbability(i32);

impl FixedLogProbability {
    /// Number of fractional bits of the raw value.
    pub const FRACTION_BITS: u32 = 16;

    /// The logarithm of a probability of one. Both directions of a symmetric kernel report
    /// this, and the two values cancel.
    pub const ZERO: Self = Self(0);

    /// The logarithm of a probability of zero, negative infinity.
    ///
    /// As a reverse log-probability it marks a move that can never be undone by the kernel;
    /// such a move is never accepted. As a forward log-probability it is a contradiction and
    /// is reported as [`Error::InvalidProbability`].
    pub const NEVER: Self = Self(i32::MIN);

    /// Creates a log-probability from its raw value, `ln p · 2^16`.
    ///
    /// The raw value `i32::MIN` is [`NEVER`](Self::NEVER).
    #[must_use]
    pub const fn from_bits(bits: i32) -> Self {
        Self(bits)
    }

    /// Returns `ln(numerator / denominator)`, computed with integer operations only.
    ///
    /// A `numerator` of zero gives [`NEVER`](Self::NEVER). The result is within `10^-4` nats
    /// of the exact logarithm, and it is exact whenever the ratio is one. It is the same on
    /// every target.
    ///
    /// The error is a fixed property of each ratio, so the stationary distribution of a
    /// chain built on these values deviates from the exact one by a relative `2 · 10^-4` at
    /// most.
    #[must_use]
    pub const fn from_ratio(numerator: u32, denominator: NonZeroU32) -> Self {
        if numerator == 0 {
            return Self::NEVER;
        }

        Self(ln_ratio_q16(numerator, denominator.get()))
    }

    /// Creates the log-probability nearest to `value`, the natural logarithm of a
    /// probability or density.
    ///
    /// Meant for `const` items. At run time on a target without a floating-point unit this
    /// would link software floating point. Negative infinity, and any value below the
    /// representable range, becomes [`NEVER`](Self::NEVER).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProbability`] if `value` is NaN, or is 32768 or larger.
    pub const fn from_f64(value: f64) -> Result<Self, Error> {
        /// 2^16, the weight of one nat in the raw value.
        const SCALE: f64 = 65_536.0;
        /// 2^15, the first magnitude that has no raw representation.
        const LIMIT: f64 = 32_768.0;

        if value.is_nan() || value >= LIMIT {
            return Err(Error::InvalidProbability);
        }

        if value <= -LIMIT {
            return Ok(Self::NEVER);
        }

        Ok(Self(round_to_i32(value * SCALE)))
    }

    /// Returns the raw value, `ln p · 2^16`.
    #[must_use]
    pub const fn to_bits(self) -> i32 {
        self.0
    }

    /// Returns `true` for [`NEVER`](Self::NEVER), the logarithm of a probability of zero.
    #[must_use]
    pub const fn is_never(self) -> bool {
        self.0 == i32::MIN
    }
}

/// Rounds a value with a magnitude below 2^31 to the nearest integer, ties away from zero.
#[expect(
    clippy::cast_possible_truncation,
    reason = "callers pass values within the range of the target type"
)]
const fn round_to_i32(value: f64) -> i32 {
    if value < 0.0 {
        (value - 0.5) as i32
    } else {
        (value + 0.5) as i32
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use super::FixedLogProbability;
    use crate::Error;

    /// Converts a log-probability to a float for comparisons.
    fn to_f64(value: FixedLogProbability) -> f64 {
        f64::from(value.to_bits()) / 65_536.0
    }

    /// The integer logarithm of a ratio stays within the documented error.
    #[test]
    fn ratio_logarithm_stays_within_the_documented_error() {
        for numerator in [1_u32, 2, 3, 7, 10, 1_000, 65_537, 1 << 31, u32::MAX] {
            for denominator in [1_u32, 2, 3, 5, 12, 999, 1 << 20, u32::MAX] {
                let exact = (f64::from(numerator) / f64::from(denominator)).ln();
                let fixed = FixedLogProbability::from_ratio(
                    numerator,
                    NonZeroU32::new(denominator).expect("not zero"),
                );

                assert!(
                    (to_f64(fixed) - exact).abs() < 1.0e-4,
                    "{numerator}/{denominator}"
                );
            }
        }
    }

    /// A ratio of one has a logarithm of exactly zero, and zero has none.
    #[test]
    fn ratio_edge_cases_are_exact() {
        let seven = NonZeroU32::new(7).expect("not zero");

        assert_eq!(
            FixedLogProbability::from_ratio(7, seven),
            FixedLogProbability::ZERO
        );
        assert!(FixedLogProbability::from_ratio(0, seven).is_never());
        assert!(!FixedLogProbability::from_ratio(1, seven).is_never());
    }

    /// Float conversion rounds to nearest and maps the ends of the real line.
    #[test]
    fn float_conversion_covers_the_real_line() {
        assert_eq!(
            FixedLogProbability::from_f64(-0.5),
            Ok(FixedLogProbability::from_bits(-(1 << 15)))
        );
        assert_eq!(
            FixedLogProbability::from_f64(1.25),
            Ok(FixedLogProbability::from_bits(5 << 14))
        );
        assert_eq!(
            FixedLogProbability::from_f64(f64::NEG_INFINITY),
            Ok(FixedLogProbability::NEVER)
        );
        assert_eq!(
            FixedLogProbability::from_f64(-1.0e9),
            Ok(FixedLogProbability::NEVER)
        );

        for value in [f64::NAN, f64::INFINITY, 32_768.0] {
            assert_eq!(
                FixedLogProbability::from_f64(value),
                Err(Error::InvalidProbability)
            );
        }
    }
}
