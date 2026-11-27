//! The scalar types an annealer can minimize, and the acceptance rule each one uses.

use core::ops::Sub;

use rand_core::Rng;

use crate::tempering::accept_swap_real;
use crate::{
    Error, FixedLogProbability, FixedTemperature, accept_integer_hastings, accept_swap_integer,
    decide, log_acceptance,
};

/// The logarithm of a proposal probability, in the representation an energy type uses.
///
/// Implemented by `f32` and `f64` for the floating-point path and by
/// [`FixedLogProbability`] for the integer path.
pub trait LogProbability: Copy {
    /// What both directions of a symmetric kernel report: the two values cancel.
    const SYMMETRIC: Self;
}

impl LogProbability for f32 {
    const SYMMETRIC: Self = 0.0;
}

impl LogProbability for f64 {
    const SYMMETRIC: Self = 0.0;
}

impl LogProbability for FixedLogProbability {
    const SYMMETRIC: Self = Self::ZERO;
}

/// A scalar the annealer can minimize. Lower is better.
///
/// The energy type selects the arithmetic of the whole acceptance test:
///
/// | Energy | Temperature | Log-probabilities | Acceptance |
/// |---|---|---|---|
/// | `f32`, `f64` | the same type | the same type | [`log_acceptance`] and [`decide`], with `libm` logarithms |
/// | [`Lexicographic<S, N>`](crate::Lexicographic) | `[S::Temperature; N]` | that of `S` | the rule of `S`, on the first level a move changes |
/// | `i32`, `i64` | [`FixedTemperature`] | [`FixedLogProbability`] | [`accept_integer_hastings`], integer operations only |
///
/// Pick an integer energy when the objective is integer-valued or fixed point. The run is
/// then bit-identical on every target by construction, the tracked energy cannot drift, and
/// no floating-point routine is linked on a core without a floating-point unit. A
/// fixed-point energy is an integer energy in scaled units, annealed with a temperature in
/// the same units.
///
/// Pick a floating-point energy for real-valued objectives.
///
/// Both families support asymmetric proposal kernels through the Metropolis-Hastings
/// correction.
pub trait Energy: Copy + PartialOrd + Sub<Output = Self> {
    /// The temperature type a [`Schedule`](crate::Schedule) must produce for this energy.
    type Temperature: Copy;

    /// The type of the proposal log-probabilities in a [`Proposed`](crate::Proposed) move.
    type LogProbability: LogProbability;

    /// The energy change of a move that changes nothing.
    const ZERO: Self;

    /// The temperature of zero, at which no move that worsens the energy is accepted.
    const FROZEN: Self::Temperature;

    /// Returns `true` if the value is not a number. Always `false` for integers.
    #[must_use]
    fn is_nan(self) -> bool;

    /// Returns the energy after a move with energy change `delta` was applied to `self`.
    ///
    /// Floating-point energies add; integer energies add with saturation, so a total that
    /// leaves the range of the type sticks to the bound instead of wrapping around.
    #[must_use]
    fn add_delta(self, delta: Self) -> Self;

    /// Checks that a schedule value can be used as a temperature.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTemperature`] for a floating-point temperature that is NaN,
    /// negative or infinite. Every [`FixedTemperature`] is valid.
    fn check_temperature(temperature: Self::Temperature) -> Result<(), Error>;

    /// Returns `true` if this energy change is at most `threshold`.
    ///
    /// This is the comparison of [`Threshold`](crate::Threshold) accepting, where the
    /// schedule value is a bound on the worsening instead of a temperature. The bound is
    /// inclusive. NaN is not within any threshold. For integer energies the comparison is
    /// exact in fixed point, so a threshold of 3.99 admits a worsening of three and not of
    /// four.
    #[must_use]
    fn within_threshold(self, threshold: Self::Temperature) -> bool;

    /// Decides whether two replicas at different temperatures exchange their states.
    ///
    /// `difference` is the energy of replica `a` minus that of replica `b`. The exchange is
    /// accepted with probability `min(1, exp((1 / T_a - 1 / T_b) · difference))`, the ratio
    /// that keeps the joint distribution of [`ParallelTempering`](crate::ParallelTempering)
    /// invariant. See [`log_swap_acceptance`](crate::log_swap_acceptance) for floating-point
    /// and [`accept_swap_integer`] for integer energies; a
    /// [`Lexicographic`](crate::Lexicographic) energy decides on the first level in which
    /// the two replicas differ, with the temperatures of that level.
    ///
    /// # Errors
    ///
    /// Floating-point energies report [`Error::NonFiniteEnergy`] for a NaN difference and
    /// [`Error::InvalidTemperature`] for a temperature that is NaN, negative or infinite.
    /// Integer energies never fail.
    fn accept_swap<R: Rng + ?Sized>(
        difference: Self,
        temperature_a: Self::Temperature,
        temperature_b: Self::Temperature,
        rng: &mut R,
    ) -> Result<bool, Error>;

    /// Decides whether a move with energy change `delta` is accepted at `temperature`.
    ///
    /// Draws from `rng` only if the outcome is open; the exact consumption is documented at
    /// [`decide`] for floating-point and at [`accept_integer_hastings`] for integer energies.
    ///
    /// # Errors
    ///
    /// Floating-point energies report what [`log_acceptance`] reports. Integer energies
    /// report what [`accept_integer_hastings`] reports, which is nothing for a symmetric
    /// kernel.
    fn accept<R: Rng + ?Sized>(
        delta: Self,
        temperature: Self::Temperature,
        log_q_forward: Self::LogProbability,
        log_q_reverse: Self::LogProbability,
        rng: &mut R,
    ) -> Result<bool, Error>;
}

/// Implements [`Energy`] for a floating-point type through the log-domain rule.
macro_rules! impl_float_energy {
    ($float:ty) => {
        impl Energy for $float {
            type Temperature = Self;
            type LogProbability = Self;

            const ZERO: Self = 0.0;
            const FROZEN: Self = 0.0;

            fn is_nan(self) -> bool {
                self.is_nan()
            }

            fn within_threshold(self, threshold: Self) -> bool {
                self <= threshold
            }

            fn add_delta(self, delta: Self) -> Self {
                self + delta
            }

            fn check_temperature(temperature: Self) -> Result<(), Error> {
                if !temperature.is_finite() || temperature < 0.0 {
                    return Err(Error::InvalidTemperature);
                }

                Ok(())
            }

            fn accept_swap<R: Rng + ?Sized>(
                difference: Self,
                temperature_a: Self,
                temperature_b: Self,
                rng: &mut R,
            ) -> Result<bool, Error> {
                accept_swap_real(difference, temperature_a, temperature_b, rng)
            }

            fn accept<R: Rng + ?Sized>(
                delta: Self,
                temperature: Self,
                log_q_forward: Self,
                log_q_reverse: Self,
                rng: &mut R,
            ) -> Result<bool, Error> {
                let log_alpha = log_acceptance(delta, temperature, log_q_forward, log_q_reverse)?;

                Ok(decide(log_alpha, rng))
            }
        }
    };
}

/// Implements [`Energy`] for a signed integer type through the integer acceptance rule.
macro_rules! impl_integer_energy {
    ($integer:ty) => {
        impl Energy for $integer {
            type Temperature = FixedTemperature;
            type LogProbability = FixedLogProbability;

            const ZERO: Self = 0;
            const FROZEN: FixedTemperature = FixedTemperature::ZERO;

            fn is_nan(self) -> bool {
                false
            }

            fn within_threshold(self, threshold: FixedTemperature) -> bool {
                match u64::try_from(self) {
                    Ok(worsening) => {
                        worsening <= threshold.to_bits() >> FixedTemperature::FRACTION_BITS
                    }
                    Err(_) => true,
                }
            }

            fn add_delta(self, delta: Self) -> Self {
                self.saturating_add(delta)
            }

            fn check_temperature(_temperature: FixedTemperature) -> Result<(), Error> {
                Ok(())
            }

            fn accept_swap<R: Rng + ?Sized>(
                difference: Self,
                temperature_a: FixedTemperature,
                temperature_b: FixedTemperature,
                rng: &mut R,
            ) -> Result<bool, Error> {
                let difference = i64::from(difference);

                Ok(accept_swap_integer(
                    difference,
                    temperature_a,
                    temperature_b,
                    rng,
                ))
            }

            fn accept<R: Rng + ?Sized>(
                delta: Self,
                temperature: FixedTemperature,
                log_q_forward: FixedLogProbability,
                log_q_reverse: FixedLogProbability,
                rng: &mut R,
            ) -> Result<bool, Error> {
                let delta = i64::from(delta);

                accept_integer_hastings(delta, temperature, log_q_forward, log_q_reverse, rng)
            }
        }
    };
}

impl_float_energy!(f32);
impl_float_energy!(f64);
impl_integer_energy!(i32);
impl_integer_energy!(i64);
