//! Conversion of energies and temperatures to display values.

use temper_san::FixedTemperature;

/// A solver value that can be shown as an `f64`.
///
/// Implemented for the energy types of `temper-san` (`f32`, `f64`, `i32`, `i64`) and their
/// temperatures (`f32`, `f64`, [`FixedTemperature`]). The conversion is for display only:
/// `i64` values beyond 2^53 lose their last bits.
pub trait Reading: Copy {
    /// Returns the value as the nearest `f64`.
    fn reading(self) -> f64;
}

impl Reading for f64 {
    fn reading(self) -> f64 {
        self
    }
}

impl Reading for f32 {
    fn reading(self) -> f64 {
        f64::from(self)
    }
}

impl Reading for i32 {
    fn reading(self) -> f64 {
        f64::from(self)
    }
}

impl Reading for i64 {
    fn reading(self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a display value does not need more than 53 bits"
        )]
        let value = self as f64;

        value
    }
}

impl Reading for FixedTemperature {
    fn reading(self) -> f64 {
        /// The value of one raw unit, `2^-16`.
        const UNIT: f64 = 1.0 / 65_536.0;

        const {
            assert!(
                FixedTemperature::FRACTION_BITS == 16,
                "UNIT is 2^-FRACTION_BITS"
            );
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "a display value does not need more than 53 bits"
        )]
        let bits = self.to_bits() as f64;

        bits * UNIT
    }
}
