//! Cooling schedules: the temperature as a function of the step index.

use crate::{Error, Real};

/// A cooling schedule.
///
/// A schedule is a pure function of the step index. It holds no position of its own, which
/// keeps the annealer resumable and lets callers inspect any point of the curve.
///
/// Returned temperatures must be finite and non-negative. The annealer checks this on every
/// step and reports [`Error::InvalidTemperature`] otherwise. A temperature of exactly zero
/// is valid and means greedy descent.
///
/// Implement this trait for a schedule with parameters, or wrap a closure in [`FromFn`].
pub trait Schedule<S: Real> {
    /// Returns the temperature for the proposal with index `step`, counted from zero.
    fn temperature(&self, step: u64) -> S;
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
/// use temper_sa::{FromFn, Schedule};
///
/// // Linear cooling to zero over 1000 steps.
/// let linear = FromFn(|step: u64| 1.0_f32 - (step.min(1000) as f32) / 1000.0);
///
/// assert_eq!(linear.temperature(0), 1.0);
/// assert_eq!(linear.temperature(5000), 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FromFn<F>(pub F);

impl<S: Real, F: Fn(u64) -> S> Schedule<S> for FromFn<F> {
    fn temperature(&self, step: u64) -> S {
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
    #[expect(
        clippy::float_cmp,
        reason = "the expected values are exact by construction"
    )]
    fn integer_power_is_exact_for_powers_of_two() {
        assert_eq!(integer_power(0.5_f64, 0), 1.0);
        assert_eq!(integer_power(0.5_f64, 1), 0.5);
        assert_eq!(integer_power(0.5_f64, 10), 1.0 / 1024.0);
        assert_eq!(integer_power(2.0_f32, 13), 8192.0);
    }

    /// The geometric schedule starts at `initial` and shrinks by `ratio` per step.
    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "the expected values are exact by construction"
    )]
    fn geometric_follows_its_formula() {
        let schedule = Geometric::new(8.0_f64, 0.5).unwrap();

        assert_eq!(schedule.temperature(0), 8.0);
        assert_eq!(schedule.temperature(3), 1.0);
        assert_eq!(schedule.temperature(u64::MAX), 0.0);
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

    /// A closure wrapped in `FromFn` is called with the step index.
    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "the expected values are exact by construction"
    )]
    fn from_fn_forwards_the_step() {
        let schedule = FromFn(|step: u64| if step < 2 { 1.0_f32 } else { 0.0 });

        assert_eq!(schedule.temperature(1), 1.0);
        assert_eq!(schedule.temperature(2), 0.0);
    }
}
