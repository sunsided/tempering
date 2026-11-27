//! Cooling schedules in fixed point, for annealing integer energies.

use crate::fixed::round_to_u64;
use crate::{Error, FixedTemperature, Schedule};

/// Exponential cooling in fixed point: `T(k) = initial · ratio^k`.
///
/// The integer counterpart of [`Geometric`](crate::Geometric). The ratio is a fraction below
/// one with 32 fractional bits. As in the floating-point schedule, the power is computed by
/// repeated squaring from the step index, so the temperature of step `k` does not depend on
/// how the run was sliced. Every operation is a 32-bit by 32-bit multiplication that rounds
/// down, which makes the schedule bit-identical on every target.
///
/// Rounding down means the temperature can be lower than the exact value by a relative
/// `2^-26` at most, and it reaches exactly zero for large `k`, after which the annealer
/// descends greedily.
///
/// # Examples
///
/// Both constructors are `const fn`, so a schedule written with decimal numbers costs no
/// floating-point code at run time:
///
/// ```
/// use temper_san::{FixedGeometric, FixedTemperature, Schedule};
///
/// const COOLING: FixedGeometric = match FixedGeometric::from_f64(150.0, 0.5) {
///     Ok(schedule) => schedule,
///     Err(_) => panic!("valid schedule parameters"),
/// };
///
/// assert_eq!(COOLING.temperature(0), FixedTemperature::from_integer(150));
/// assert_eq!(COOLING.temperature(1), FixedTemperature::from_integer(75));
/// assert_eq!(COOLING.temperature(200), FixedTemperature::ZERO);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "super::persist::FixedGeometricParts")
)]
pub struct FixedGeometric {
    /// Temperature at step zero. Never zero.
    initial: FixedTemperature,
    /// Factor applied per step, as `ratio · 2^32`. Never zero.
    ratio: u32,
}

impl FixedGeometric {
    /// Creates a geometric schedule from its raw parameters.
    ///
    /// `ratio` is the cooling factor times `2^32`; the factor is therefore always below one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `initial` or `ratio` is zero.
    pub const fn new(initial: FixedTemperature, ratio: u32) -> Result<Self, Error> {
        if initial.is_zero() || ratio == 0 {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { initial, ratio })
    }

    /// Creates the geometric schedule nearest to an initial temperature and a cooling factor.
    ///
    /// Meant for `const` items; at run time on a target without a floating-point unit this
    /// would link software floating point. A `ratio` of exactly one is stored as the largest
    /// representable factor, `1 - 2^-32`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `initial` is a positive value that
    /// [`FixedTemperature::from_f64`] accepts and does not round to zero, and `ratio` lies
    /// in `(0, 1]` and does not round to zero.
    pub const fn from_f64(initial: f64, ratio: f64) -> Result<Self, Error> {
        /// 2^32, the weight of a factor of one in the raw ratio.
        const SCALE: f64 = 4_294_967_296.0;

        let Ok(initial) = FixedTemperature::from_f64(initial) else {
            return Err(Error::InvalidParameter);
        };

        if !(ratio > 0.0 && ratio <= 1.0) {
            return Err(Error::InvalidParameter);
        }

        let scaled = round_to_u64(ratio * SCALE);
        let ratio = if scaled > u32::MAX as u64 {
            u32::MAX
        } else {
            low_word(scaled)
        };

        Self::new(initial, ratio)
    }

    /// Creates the geometric schedule that cools from `initial` to about `last` in `steps`
    /// steps.
    ///
    /// The counterpart of [`Geometric::between`](crate::Geometric::between), without a
    /// logarithm: the ratio is found by bisection over its 32 bits, using the schedule's own
    /// integer arithmetic. The result is the fastest cooling whose temperature at `steps` is
    /// still at least `last`, so `T(steps)` is `last` or the smallest reachable value above
    /// it. This is a `const fn` and costs about two thousand multiplications when it does
    /// run on the target.
    ///
    /// If even the slowest representable ratio, `1 - 2^-32`, falls below `last` within
    /// `steps`, that ratio is used.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `initial`, `last` or `steps` is zero, or if
    /// `last` is above `initial`.
    ///
    /// # Examples
    ///
    /// ```
    /// use temper_san::{FixedGeometric, FixedTemperature, Schedule};
    ///
    /// const COOLING: FixedGeometric = match FixedGeometric::between(
    ///     FixedTemperature::from_integer(64),
    ///     FixedTemperature::from_integer(1),
    ///     6,
    /// ) {
    ///     Ok(schedule) => schedule,
    ///     Err(_) => panic!("valid schedule parameters"),
    /// };
    ///
    /// assert_eq!(COOLING.temperature(6), FixedTemperature::from_integer(1));
    /// assert!(COOLING.temperature(7) < FixedTemperature::from_integer(1));
    /// ```
    pub const fn between(
        initial: FixedTemperature,
        last: FixedTemperature,
        steps: u64,
    ) -> Result<Self, Error> {
        if last.is_zero() || last.to_bits() > initial.to_bits() || steps == 0 {
            return Err(Error::InvalidParameter);
        }

        Self::new(initial, slowest_ratio_reaching(initial, last, steps))
    }

    /// Returns the temperature at `step`, like [`Schedule::temperature`], in a `const fn`.
    #[must_use]
    pub const fn at(&self, step: u64) -> FixedTemperature {
        cooled(self.initial, self.ratio, step)
    }

    /// Returns the temperature at step zero.
    #[must_use]
    pub const fn initial(&self) -> FixedTemperature {
        self.initial
    }

    /// Returns the cooling factor per step as `ratio · 2^32`.
    #[must_use]
    pub const fn ratio_bits(&self) -> u32 {
        self.ratio
    }
}

impl Schedule<FixedTemperature> for FixedGeometric {
    fn temperature(&self, step: u64) -> FixedTemperature {
        self.at(step)
    }
}

/// Returns `initial · (ratio / 2^32)^step` by repeated squaring, every product rounded down.
///
/// The result does not decrease when `ratio` increases, because every operation involved
/// is monotone; [`slowest_ratio_reaching`] relies on that.
const fn cooled(initial: FixedTemperature, ratio: u32, step: u64) -> FixedTemperature {
    let mut temperature = initial;
    let mut square = ratio;
    let mut remaining = step;

    while remaining > 0 && !temperature.is_zero() {
        if remaining & 1 == 1 {
            temperature = temperature.scaled(square);
        }

        square = squared(square);
        remaining >>= 1;
    }

    temperature
}

/// Returns the smallest ratio that keeps the temperature at `steps` at or above `last`.
///
/// Bisects the 32 bits of the ratio. Returns `u32::MAX`, the slowest cooling there is, if
/// no ratio satisfies the condition.
const fn slowest_ratio_reaching(
    initial: FixedTemperature,
    last: FixedTemperature,
    steps: u64,
) -> u32 {
    let mut low = 1_u32;
    let mut high = u32::MAX;

    while low < high {
        let middle = low + (high - low) / 2;

        if cooled(initial, middle, steps).to_bits() >= last.to_bits() {
            high = middle;
        } else {
            low = middle + 1;
        }
    }

    low
}

/// Returns the square of a fraction with 32 fractional bits, rounded down.
const fn squared(fraction: u32) -> u32 {
    let wide = fraction as u64;

    low_word((wide * wide) >> 32)
}

/// Returns the low 32 bits of `value`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "taking the low word is the purpose of this function"
)]
const fn low_word(value: u64) -> u32 {
    value as u32
}

#[cfg(test)]
mod tests {
    use super::{FixedGeometric, squared};
    use crate::{Error, FixedTemperature, Schedule};

    /// Converts a fixed-point temperature to a float for comparisons.
    #[expect(
        clippy::cast_precision_loss,
        reason = "test temperatures are far below 2^53 raw units"
    )]
    fn to_f64(temperature: FixedTemperature) -> f64 {
        temperature.to_bits() as f64 / 65_536.0
    }

    /// A ratio of one half is exact, so the schedule must halve bit for bit.
    #[test]
    fn halving_schedule_is_exact() {
        let schedule = FixedGeometric::new(FixedTemperature::from_integer(64), 1 << 31).unwrap();

        assert_eq!(schedule.temperature(0), FixedTemperature::from_integer(64));
        assert_eq!(schedule.temperature(3), FixedTemperature::from_integer(8));
        assert_eq!(schedule.temperature(22), FixedTemperature::from_bits(1));
        assert_eq!(schedule.temperature(23), FixedTemperature::ZERO);
        assert_eq!(schedule.temperature(u64::MAX), FixedTemperature::ZERO);
    }

    /// The fixed-point curve follows the real one closely and never rises above it.
    #[test]
    fn follows_the_floating_point_curve() {
        let schedule = FixedGeometric::from_f64(150.0, 0.993).unwrap();

        for step in [0_u32, 1, 2, 63, 64, 500, 1_024, 3_000] {
            let exact = 150.0 * 0.993_f64.powi(i32::try_from(step).unwrap());
            let fixed = to_f64(schedule.temperature(u64::from(step)));

            assert!(fixed <= exact + 1.0e-6, "step {step}: {fixed} > {exact}");
            assert!(exact - fixed <= exact * 1.0e-6 + 2.0e-4, "step {step}");
        }
    }

    /// The temperature never increases from one step to the next.
    #[test]
    fn never_increases() {
        let schedule = FixedGeometric::from_f64(10.0, 0.9).unwrap();
        let mut previous = schedule.temperature(0);

        for step in 1..400 {
            let current = schedule.temperature(step);

            assert!(current <= previous, "step {step}");
            previous = current;
        }
    }

    /// Parameters without a meaning are refused; a ratio of one is clamped.
    #[test]
    fn rejects_invalid_parameters() {
        let warm = FixedTemperature::from_integer(1);

        assert_eq!(
            FixedGeometric::new(FixedTemperature::ZERO, 1),
            Err(Error::InvalidParameter)
        );
        assert_eq!(FixedGeometric::new(warm, 0), Err(Error::InvalidParameter));

        for (initial, ratio) in [
            (0.0, 0.5),
            (-1.0, 0.5),
            (1.0, 0.0),
            (1.0, 1.5),
            (1.0, f64::NAN),
        ] {
            assert_eq!(
                FixedGeometric::from_f64(initial, ratio),
                Err(Error::InvalidParameter)
            );
        }

        assert_eq!(
            FixedGeometric::from_f64(1.0, 1.0).unwrap().ratio_bits(),
            u32::MAX
        );
    }

    /// The bisected ratio reaches the end temperature and no faster ratio does.
    #[test]
    fn between_finds_the_fastest_ratio_that_reaches_the_end() {
        let start = FixedTemperature::from_integer(150);
        let end = FixedTemperature::from_f64(0.25).unwrap();
        let schedule = FixedGeometric::between(start, end, 4_000).unwrap();

        assert_eq!(schedule.temperature(0), start);
        assert!(schedule.temperature(4_000) >= end);
        assert!(to_f64(schedule.temperature(4_000)) - 0.25 < 1.0e-3);

        let faster = FixedGeometric::new(start, schedule.ratio_bits() - 1).unwrap();
        assert!(faster.temperature(4_000) < end);

        let ratio = f64::from(schedule.ratio_bits()) / 4_294_967_296.0;
        assert!((ratio - (0.25_f64 / 150.0).powf(1.0 / 4_000.0)).abs() < 1.0e-8);
    }

    /// Reversed and empty ranges are refused; an unreachable end uses the slowest ratio.
    #[test]
    fn between_validates_its_range() {
        let one = FixedTemperature::from_integer(1);
        let two = FixedTemperature::from_integer(2);

        assert_eq!(
            FixedGeometric::between(one, two, 10),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            FixedGeometric::between(two, FixedTemperature::ZERO, 10),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            FixedGeometric::between(two, one, 0),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            FixedGeometric::between(two, two, 1 << 40)
                .unwrap()
                .ratio_bits(),
            u32::MAX
        );
    }

    /// Squaring rounds down and maps one half to one quarter.
    #[test]
    fn squares_fractions() {
        assert_eq!(squared(1 << 31), 1 << 30);
        assert_eq!(squared(u32::MAX), u32::MAX - 1);
        assert_eq!(squared(1), 0);
    }
}
