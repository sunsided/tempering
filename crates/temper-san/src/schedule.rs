//! Cooling schedules: the temperature as a function of the step index.

mod adaptive;
mod fixed_point;
#[cfg(feature = "serde")]
mod persist;

pub use adaptive::LamSwartz;
pub use fixed_point::FixedGeometric;

use crate::{Error, Real};

/// What a schedule is told about each decided proposal, see [`Schedule::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Decision {
    /// Index of the decided proposal, counted from zero.
    pub step: u64,
    /// Whether the move was accepted.
    pub accepted: bool,
    /// Whether the move would have worsened the energy, accepted or not.
    pub worsening: bool,
}

/// A cooling schedule.
///
/// Most schedules are a pure function of the step index. They hold no position of their
/// own, which keeps the annealer resumable and lets callers inspect any point of the curve.
/// An adaptive schedule such as [`LamSwartz`] additionally listens to the outcome of every
/// decision through [`observe`](Self::observe).
///
/// An array of schedules is a schedule for an array of temperatures, one per level of a
/// [`Lexicographic`](crate::Lexicographic) energy.
///
/// `T` is the temperature type of the energy being annealed, see
/// [`Energy::Temperature`](crate::Energy::Temperature): the energy type itself for
/// floating-point energies and [`FixedTemperature`](crate::FixedTemperature) for integer
/// energies.
///
/// Floating-point temperatures must be finite and non-negative. The annealer checks this on
/// every step and reports [`Error::InvalidTemperature`] otherwise. A temperature of exactly
/// zero is valid and means greedy descent.
///
/// Implement this trait for a schedule with parameters, or wrap a closure in [`FromFn`].
pub trait Schedule<T> {
    /// Returns the temperature for the proposal with index `step`, counted from zero.
    fn temperature(&self, step: u64) -> T;

    /// Tells the schedule how a proposal was decided.
    ///
    /// The annealer calls this once per decided proposal, in order, right after the
    /// decision. The default does nothing, which is right for every schedule that is a
    /// function of the step index. An adaptive schedule updates its state here. It must
    /// depend on the decisions only, never on a clock or on how often
    /// [`temperature`](Self::temperature) was read, so that a run stays reproducible.
    fn observe(&mut self, decision: Decision) {
        let _ = decision;
    }
}

/// One schedule per level: the temperatures of a lexicographic energy.
impl<T, S: Schedule<T>, const N: usize> Schedule<[T; N]> for [S; N] {
    fn temperature(&self, step: u64) -> [T; N] {
        core::array::from_fn(|level| self[level].temperature(step))
    }

    fn observe(&mut self, decision: Decision) {
        for schedule in self {
            schedule.observe(decision);
        }
    }
}

/// The same value at every step.
///
/// As a temperature this is a Metropolis sampler at a fixed temperature; as a threshold it
/// is a fixed tolerance. [`Annealer::hill_climbing`](crate::Annealer::hill_climbing) uses it
/// with a value of zero.
///
/// # Examples
///
/// ```
/// use temper_san::{Constant, Schedule};
///
/// assert_eq!(Constant(2.5_f32).temperature(0), 2.5);
/// assert_eq!(Constant(2.5_f32).temperature(1_000_000), 2.5);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constant<T>(pub T);

impl<T: Copy> Schedule<T> for Constant<T> {
    fn temperature(&self, _step: u64) -> T {
        self.0
    }
}

/// Exponential cooling: `T(k) = initial · ratio^k`.
///
/// The power is computed by repeated squaring from the step index, not by multiplying a
/// running value, so the temperature of step `k` does not depend on how the run was sliced
/// and needs no transcendental function.
///
/// For large `k` the temperature underflows to zero, after which the annealer descends
/// greedily.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::GeometricParts<S>",
        bound(deserialize = "S: Real + serde::Deserialize<'de>")
    )
)]
pub struct Geometric<S> {
    /// Temperature at step zero. Finite and positive.
    initial: S,
    /// Factor applied per step. In `(0, 1]`.
    ratio: S,
}

impl<S: Real> Geometric<S> {
    /// Creates a geometric schedule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `initial` is finite and positive and
    /// `ratio` lies in `(0, 1]`.
    pub fn new(initial: S, ratio: S) -> Result<Self, Error> {
        let initial_ok = initial.is_finite() && initial > S::ZERO;
        let ratio_ok = ratio > S::ZERO && ratio <= S::ONE;

        if !(initial_ok && ratio_ok) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { initial, ratio })
    }

    /// Creates the geometric schedule that cools from `initial` to `last` in `steps` steps.
    ///
    /// The ratio is `(last / initial)^(1 / steps)`, so that `T(0) = initial` and
    /// `T(steps) = last` up to floating-point rounding. It is computed once, here, with the
    /// `libm` logarithm and exponential; reading the schedule afterwards still needs
    /// multiplications only. After `steps` the schedule keeps cooling at the same rate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `initial` is finite and positive, `last`
    /// is positive and not above `initial`, and `steps` is not zero. A `last` so far below
    /// `initial` that their quotient underflows to zero is refused as well.
    ///
    /// # Examples
    ///
    /// ```
    /// use temper_san::{Geometric, Schedule};
    ///
    /// let cooling = Geometric::between(10.0_f64, 0.01, 5_000)?;
    ///
    /// assert_eq!(cooling.temperature(0), 10.0);
    /// assert!((cooling.temperature(5_000) - 0.01).abs() < 1.0e-9);
    /// # Ok::<(), temper_san::Error>(())
    /// ```
    pub fn between(initial: S, last: S, steps: u64) -> Result<Self, Error> {
        let range_ok = initial.is_finite() && last > S::ZERO && last <= initial;

        if !range_ok || steps == 0 {
            return Err(Error::InvalidParameter);
        }

        let ratio = ((last / initial).ln() / S::from_count(steps)).exp();

        Self::new(initial, ratio)
    }

    /// Returns the temperature at step zero.
    #[must_use]
    pub const fn initial(&self) -> S {
        self.initial
    }

    /// Returns the factor applied per step.
    #[must_use]
    pub const fn ratio(&self) -> S {
        self.ratio
    }
}

impl<S: Real> Schedule<S> for Geometric<S> {
    fn temperature(&self, step: u64) -> S {
        self.initial * integer_power(self.ratio, step)
    }
}

/// Logarithmic cooling: `T(k) = scale / ln(k + 2)`.
///
/// This is the slow schedule of the classic convergence proofs. The offset of two makes step
/// zero well defined, with `T(0) = scale / ln 2`.
///
/// The step index is converted with [`Real::from_count`]. Beyond the mantissa width (2^24
/// steps for `f32`, 2^53 for `f64`) neighboring steps round to the same value, so the
/// schedule becomes piecewise constant there. It never increases.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::LogarithmicParts<S>",
        bound(deserialize = "S: Real + serde::Deserialize<'de>")
    )
)]
pub struct Logarithmic<S> {
    /// Numerator of the schedule. Finite and positive.
    scale: S,
}

impl<S: Real> Logarithmic<S> {
    /// Creates a logarithmic schedule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `scale` is finite and positive.
    pub fn new(scale: S) -> Result<Self, Error> {
        if !(scale.is_finite() && scale > S::ZERO) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { scale })
    }
}

impl<S: Real> Schedule<S> for Logarithmic<S> {
    fn temperature(&self, step: u64) -> S {
        self.scale / S::from_count(step.saturating_add(2)).ln()
    }
}

/// A schedule defined by a function of the step index.
///
/// # Examples
///
/// ```
/// use temper_san::{FromFn, Schedule};
///
/// // Linear cooling to zero over 1000 steps.
/// let linear = FromFn(|step: u64| 1.0_f32 - (step.min(1000) as f32) / 1000.0);
///
/// assert_eq!(linear.temperature(0), 1.0);
/// assert_eq!(linear.temperature(5000), 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FromFn<F>(pub F);

impl<T, F: Fn(u64) -> T> Schedule<T> for FromFn<F> {
    fn temperature(&self, step: u64) -> T {
        (self.0)(step)
    }
}

/// Returns `base^exponent` by repeated squaring.
///
/// Uses at most 64 squarings and 64 multiplications, and only multiplication, so the result
/// is reproducible wherever multiplication is.
fn integer_power<S: Real>(base: S, exponent: u64) -> S {
    let mut result = S::ONE;
    let mut square = base;
    let mut remaining = exponent;

    while remaining > 0 {
        if remaining & 1 == 1 {
            result = result * square;
        }

        square = square * square;
        remaining >>= 1;
    }

    result
}

#[cfg(test)]
mod tests {
    use super::{FromFn, Geometric, Logarithmic, Schedule, integer_power};
    use crate::Error;

    /// Powers of two are exact, so repeated squaring must reproduce them bit for bit.
    #[test]
    fn integer_power_is_exact_for_powers_of_two() {
        assert_eq!(integer_power(0.5_f64, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(integer_power(0.5_f64, 1).to_bits(), 0.5_f64.to_bits());
        assert_eq!(
            integer_power(0.5_f64, 10).to_bits(),
            (1.0_f64 / 1024.0).to_bits()
        );
        assert_eq!(integer_power(2.0_f32, 13).to_bits(), 8192.0_f32.to_bits());
    }

    /// The geometric schedule starts at `initial` and shrinks by `ratio` per step.
    #[test]
    fn geometric_follows_its_formula() {
        let schedule = Geometric::new(8.0_f64, 0.5).unwrap();

        assert_eq!(schedule.temperature(0).to_bits(), 8.0_f64.to_bits());
        assert_eq!(schedule.temperature(3).to_bits(), 1.0_f64.to_bits());
        assert_eq!(schedule.temperature(u64::MAX).to_bits(), 0.0_f64.to_bits());
    }

    /// Parameters outside the documented ranges are refused.
    #[test]
    fn geometric_rejects_invalid_parameters() {
        assert_eq!(Geometric::new(0.0_f32, 0.9), Err(Error::InvalidParameter));
        assert_eq!(Geometric::new(f32::NAN, 0.9), Err(Error::InvalidParameter));
        assert_eq!(Geometric::new(1.0_f32, 0.0), Err(Error::InvalidParameter));
        assert_eq!(Geometric::new(1.0_f32, 1.5), Err(Error::InvalidParameter));
        assert_eq!(
            Geometric::new(1.0_f32, f32::NAN),
            Err(Error::InvalidParameter)
        );
        assert!(Geometric::new(1.0_f32, 1.0).is_ok());
    }

    /// A schedule between two temperatures starts at the first and reaches the second.
    #[test]
    fn geometric_between_hits_both_ends() {
        let schedule = Geometric::between(8.0_f64, 1.0, 3).unwrap();

        assert_eq!(schedule.temperature(0).to_bits(), 8.0_f64.to_bits());
        assert!((schedule.ratio() - 0.5).abs() < 1.0e-15);
        assert!((schedule.temperature(3) - 1.0).abs() < 1.0e-12);

        let single = Geometric::between(250.0_f32, 0.5, 20_000).unwrap();
        assert!((single.temperature(20_000) - 0.5).abs() < 1.0e-2);
        assert!(single.temperature(10_000) > single.temperature(10_001));
    }

    /// A constant schedule is a valid special case; reversed or empty ranges are not.
    #[test]
    fn geometric_between_validates_its_range() {
        let flat = Geometric::between(2.0_f64, 2.0, 10).unwrap();
        assert_eq!(flat.ratio().to_bits(), 1.0_f64.to_bits());

        for (initial, last, steps) in [
            (1.0, 2.0, 10),
            (1.0, 0.0, 10),
            (1.0, -1.0, 10),
            (1.0, 0.5, 0),
            (f64::INFINITY, 0.5, 10),
            (f64::NAN, 0.5, 10),
            (1.0, f64::NAN, 10),
            (1.0e300, 1.0e-300, 10),
        ] {
            assert_eq!(
                Geometric::between(initial, last, steps),
                Err(Error::InvalidParameter),
                "{initial} to {last} in {steps}"
            );
        }
    }

    /// The logarithmic schedule is finite at step zero and decreases monotonically.
    #[test]
    fn logarithmic_decreases_from_a_finite_start() {
        let schedule = Logarithmic::new(1.0_f64).unwrap();
        let start = schedule.temperature(0);

        assert!((start - 1.0 / core::f64::consts::LN_2).abs() < 1.0e-12);
        assert!(schedule.temperature(1) < start);
        assert!(schedule.temperature(u64::MAX) > 0.0);
        assert_eq!(Logarithmic::new(-1.0_f64), Err(Error::InvalidParameter));
    }

    /// An array of schedules produces one temperature per level.
    #[test]
    fn array_of_schedules_is_a_schedule_of_arrays() {
        let levels = [
            Geometric::new(8.0_f64, 0.5).unwrap(),
            Geometric::new(1.0_f64, 1.0).unwrap(),
        ];

        assert_eq!(
            levels.temperature(2).map(f64::to_bits),
            [2.0_f64, 1.0].map(f64::to_bits)
        );
    }

    /// A closure wrapped in `FromFn` is called with the step index.
    #[test]
    fn from_fn_forwards_the_step() {
        let schedule = FromFn(|step: u64| if step < 2 { 1.0_f32 } else { 0.0 });

        assert_eq!(schedule.temperature(1).to_bits(), 1.0_f32.to_bits());
        assert_eq!(schedule.temperature(2).to_bits(), 0.0_f32.to_bits());
    }
}
