//! The fixed-point temperature of the integer annealing path.

use crate::Error;

/// A non-negative temperature in fixed point, for annealing integer energies.
///
/// The value is stored as an unsigned 64-bit integer with [`FRACTION_BITS`](Self::FRACTION_BITS)
/// fractional bits, so one unit of the raw value is `1 / 65536` energy units. The range ends
/// at about 2.8 · 10^14 energy units. The temperature has the unit of the energy it is used
/// with: for an energy that is itself fixed point, scale the temperature the same way.
///
/// Every value is a valid temperature. Zero means greedy descent.
///
/// # Floating point at compile time only
///
/// [`from_f64`](Self::from_f64) is a `const fn`. Called in a `const` item it is evaluated by
/// the compiler and leaves no floating-point code in the program, which is how a firmware
/// for a core without a floating-point unit writes its temperatures down in a readable way.
///
/// # Examples
///
/// ```
/// use temper_san::FixedTemperature;
///
/// const START: FixedTemperature = match FixedTemperature::from_f64(2.5) {
///     Ok(temperature) => temperature,
///     Err(_) => panic!("2.5 is a valid temperature"),
/// };
///
/// assert_eq!(START.to_bits(), 5 << 15);
/// assert_eq!(FixedTemperature::from_integer(3).to_bits(), 3 << 16);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct FixedTemperature(u64);

impl FixedTemperature {
    /// Number of fractional bits of the raw value.
    pub const FRACTION_BITS: u32 = 16;

    /// A temperature of zero: only moves that do not worsen the energy are accepted.
    pub const ZERO: Self = Self(0);

    /// Creates a temperature from its raw value, `temperature · 2^16`.
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Creates a temperature of a whole number of energy units.
    #[must_use]
    pub const fn from_integer(units: u32) -> Self {
        Self((units as u64) << Self::FRACTION_BITS)
    }

    /// Creates the temperature nearest to `value`.
    ///
    /// Meant for `const` items, see the type documentation. At run time on a target without
    /// a floating-point unit this would link software floating point.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTemperature`] if `value` is NaN, negative, or 2^48 or larger.
    pub const fn from_f64(value: f64) -> Result<Self, Error> {
        /// 2^48, the first value whose raw representation needs more than 64 bits.
        const LIMIT: f64 = 281_474_976_710_656.0;
        /// 2^16, the weight of one energy unit in the raw value.
        const SCALE: f64 = 65_536.0;

        if !(value >= 0.0 && value < LIMIT) {
            return Err(Error::InvalidTemperature);
        }

        Ok(Self(round_to_u64(value * SCALE)))
    }

    /// Returns the raw value, `temperature · 2^16`.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.0
    }

    /// Returns `true` for a temperature of exactly zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Returns this temperature multiplied by `factor / 2^32`, rounded down.
    ///
    /// The factor is a fraction below one with 32 fractional bits, so the result never
    /// exceeds `self`. Only 32-bit by 32-bit multiplications are used.
    #[must_use]
    pub const fn scaled(self, factor: u32) -> Self {
        Self(mul_shift_32(self.0, factor))
    }
}

/// Returns `value · factor / 2^32`, rounded down, without a 128-bit intermediate.
///
/// The result fits because `factor / 2^32` is below one.
pub(crate) const fn mul_shift_32(value: u64, factor: u32) -> u64 {
    let factor = factor as u64;
    let high = (value >> 32) * factor;
    let low = (value & 0xFFFF_FFFF) * factor;

    high + (low >> 32)
}

/// Rounds a non-negative value below 2^64 to the nearest integer.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "callers pass values in [0, 2^64), where the cast is the intended rounding step"
)]
pub(crate) const fn round_to_u64(value: f64) -> u64 {
    (value + 0.5) as u64
}

#[cfg(test)]
mod tests {
    use super::{FixedTemperature, mul_shift_32};
    use crate::Error;

    /// Whole and fractional values land on the documented raw representation.
    #[test]
    fn constructors_agree_on_the_raw_value() {
        assert_eq!(FixedTemperature::from_integer(150).to_bits(), 150 << 16);
        assert_eq!(
            FixedTemperature::from_f64(150.0),
            Ok(FixedTemperature::from_integer(150))
        );
        assert_eq!(
            FixedTemperature::from_f64(0.25),
            Ok(FixedTemperature::from_bits(1 << 14))
        );
        assert!(FixedTemperature::ZERO.is_zero());
        assert_eq!(FixedTemperature::from_f64(0.0), Ok(FixedTemperature::ZERO));
    }

    /// Values that have no fixed-point representation are refused.
    #[test]
    fn unrepresentable_values_are_refused() {
        for value in [f64::NAN, -1.0e-9, f64::INFINITY, 281_474_976_710_656.0] {
            assert_eq!(
                FixedTemperature::from_f64(value),
                Err(Error::InvalidTemperature)
            );
        }
    }

    /// The split multiplication equals the 128-bit reference for values across the range.
    #[test]
    fn split_multiplication_matches_the_wide_reference() {
        let values = [0, 1, 0xFFFF_FFFF, 1 << 32, 0x1234_5678_9ABC_DEF0, u64::MAX];
        let factors = [0, 1, 0x8000_0000, 0xFE35_3F7C, u32::MAX];

        for value in values {
            for factor in factors {
                let wide = (u128::from(value) * u128::from(factor)) >> 32;
                let reference = u64::try_from(wide).expect("the factor is below one");

                assert_eq!(mul_shift_32(value, factor), reference);
            }
        }
    }

    /// Scaling by one half halves the temperature.
    #[test]
    fn scaling_by_a_half_halves() {
        let temperature = FixedTemperature::from_integer(7);

        assert_eq!(temperature.scaled(1 << 31).to_bits(), 7 << 15);
    }
}
