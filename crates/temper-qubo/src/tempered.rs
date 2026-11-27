//! The coefficient types a QUBO can be annealed over, and their temperatures.

use planning_qubo::Coefficient;
use temper_san::{
    Energy, Error, FixedGeometric, FixedTemperature, Geometric, Schedule, fixed_geometric_ladder,
    geometric_ladder,
};

/// A QUBO coefficient type that is also an annealing energy.
///
/// The two coefficient types of `planning-qubo` take the two acceptance paths of
/// `temper-san`:
///
/// - [`i64`] is annealed with integer arithmetic only, at a [`FixedTemperature`]. Runs are
///   bit-identical on every target, and energies are exact.
/// - [`f64`] is annealed in floating point.
///
/// The trait names the cooling schedule and the ladder of each path, so that the samplers
/// are written once for both.
pub trait Tempered: Coefficient + Energy {
    /// The geometric cooling schedule of this energy type.
    type Cooling: Schedule<Self::Temperature>;

    /// Converts a temperature in energy units of the model.
    ///
    /// For [`i64`], a positive value below the fixed-point resolution of 2⁻¹⁶ becomes that
    /// resolution instead of zero, so a cold temperature never turns into greedy descent
    /// by rounding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTemperature`] unless `value` is finite and positive and, for
    /// [`i64`], below 2⁴⁸.
    fn temperature(value: f64) -> Result<Self::Temperature, Error>;

    /// Returns the geometric schedule that cools from `hot` to `cold` in `steps` steps.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `cold` is above `hot` or `steps` is zero.
    fn cooling(
        hot: Self::Temperature,
        cold: Self::Temperature,
        steps: u64,
    ) -> Result<Self::Cooling, Error>;

    /// Returns `N` temperatures in geometric progression, rung zero at `coldest`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `hottest` is below `coldest` or `N` is zero.
    fn ladder<const N: usize>(
        coldest: Self::Temperature,
        hottest: Self::Temperature,
    ) -> Result<[Self::Temperature; N], Error>;
}

impl Tempered for i64 {
    type Cooling = FixedGeometric;

    fn temperature(value: f64) -> Result<FixedTemperature, Error> {
        if !is_valid_temperature(value) {
            return Err(Error::InvalidTemperature);
        }

        let rounded = FixedTemperature::from_f64(value)?;

        Ok(FixedTemperature::from_bits(rounded.to_bits().max(1)))
    }

    fn cooling(
        hot: FixedTemperature,
        cold: FixedTemperature,
        steps: u64,
    ) -> Result<FixedGeometric, Error> {
        FixedGeometric::between(hot, cold, steps)
    }

    fn ladder<const N: usize>(
        coldest: FixedTemperature,
        hottest: FixedTemperature,
    ) -> Result<[FixedTemperature; N], Error> {
        fixed_geometric_ladder(coldest, hottest)
    }
}

impl Tempered for f64 {
    type Cooling = Geometric<f64>;

    fn temperature(value: f64) -> Result<f64, Error> {
        if !is_valid_temperature(value) {
            return Err(Error::InvalidTemperature);
        }

        Ok(value)
    }

    fn cooling(hot: f64, cold: f64, steps: u64) -> Result<Geometric<f64>, Error> {
        Geometric::between(hot, cold, steps)
    }

    fn ladder<const N: usize>(coldest: f64, hottest: f64) -> Result<[f64; N], Error> {
        geometric_ladder(coldest, hottest)
    }
}

/// Returns `true` if `value` is finite and positive.
pub(crate) fn is_valid_temperature(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

#[cfg(test)]
mod tests {
    use temper_san::{Error, FixedTemperature, Schedule};

    use super::Tempered;

    /// Both paths refuse temperatures that are not finite and positive.
    #[test]
    fn temperatures_must_be_finite_and_positive() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(i64::temperature(value), Err(Error::InvalidTemperature));
            assert_eq!(f64::temperature(value), Err(Error::InvalidTemperature));
        }

        assert_eq!(f64::temperature(2.5), Ok(2.5));
        assert_eq!(i64::temperature(2.0), Ok(FixedTemperature::from_integer(2)));
    }

    /// A positive integer temperature never rounds to greedy descent.
    #[test]
    fn tiny_integer_temperatures_stay_positive() {
        assert_eq!(i64::temperature(1.0e-9), Ok(FixedTemperature::from_bits(1)));
    }

    /// The schedules start hot and reach cold at the last step.
    #[test]
    fn cooling_spans_the_range() -> Result<(), Error> {
        let real = f64::cooling(8.0, 0.5, 100)?;
        assert!((real.temperature(0) - 8.0).abs() < 1.0e-12);
        assert!((real.temperature(100) - 0.5).abs() < 1.0e-9);

        let (hot, cold) = (i64::temperature(8.0)?, i64::temperature(0.5)?);
        let fixed = i64::cooling(hot, cold, 100)?;
        assert_eq!(fixed.temperature(0), hot);
        assert!(fixed.temperature(100) <= cold);

        Ok(())
    }

    /// Rung zero of a ladder is the coldest.
    #[test]
    fn ladders_start_cold() -> Result<(), Error> {
        let real: [f64; 3] = f64::ladder(1.0, 4.0)?;
        assert!((real[1] - 2.0).abs() < 1.0e-12);

        let fixed: [FixedTemperature; 3] =
            i64::ladder(i64::temperature(1.0)?, i64::temperature(4.0)?)?;
        assert_eq!(fixed[0], FixedTemperature::from_integer(1));
        assert_eq!(fixed[2], FixedTemperature::from_integer(4));

        Ok(())
    }
}
