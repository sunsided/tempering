//! Reading any annealing temperature as a real number, for temperature-scaled steps.

use temper_san::FixedTemperature;

/// A temperature type of `temper-san` that a step size can follow.
///
/// Implemented for the temperatures of all energy types: `f32` and `f64`, and the
/// fixed-point [`FixedTemperature`] of integer energies.
pub trait Temperature: Copy {
    /// Returns the temperature as `f64`.
    fn to_f64(self) -> f64;
}

impl Temperature for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Temperature for f64 {
    fn to_f64(self) -> f64 {
        self
    }
}

impl Temperature for FixedTemperature {
    #[expect(
        clippy::cast_precision_loss,
        reason = "temperatures above 2^53 fractional units lose precision, which a step size tolerates"
    )]
    fn to_f64(self) -> f64 {
        const ONE: f64 = 65_536.0;

        self.to_bits() as f64 / ONE
    }
}
