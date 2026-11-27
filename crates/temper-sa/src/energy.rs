//! The scalar types an annealer can minimize, and the acceptance rule each one uses.

use core::ops::Sub;

use rand_core::Rng;

use crate::{Error, FixedTemperature, accept_integer, decide, log_acceptance};

/// The logarithm of a proposal probability, in the representation an energy type uses.
///
/// Implemented by `f32` and `f64` for the floating-point path and by [`Uncorrected`] for the
/// integer path.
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

/// The log-probability type of the integer path: there is no Hastings correction.
///
/// Integer energies are annealed with the plain Metropolis rule, which is only correct for
/// symmetric proposal kernels. Making the log-probabilities of a
/// [`Proposed`](crate::Proposed) move a type without a value turns that restriction into a
/// compile-time fact: an asymmetric kernel has nowhere to put its probabilities and must use
/// a floating-point energy instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Uncorrected;

impl LogProbability for Uncorrected {
    const SYMMETRIC: Self = Self;
}

/// A scalar the annealer can minimize. Lower is better.
///
/// The energy type selects the arithmetic of the whole acceptance test:
///
/// | Energy | Temperature | Log-probabilities | Acceptance |
/// |---|---|---|---|
/// | `f32`, `f64` | the same type | the same type | [`log_acceptance`] and [`decide`], with `libm` logarithms |
/// | `i32`, `i64` | [`FixedTemperature`] | [`Uncorrected`] | [`accept_integer`], integer operations only |
///
/// Pick an integer energy when the objective is integer-valued or fixed point. The run is
/// then bit-identical on every target by construction, the tracked energy cannot drift, and
/// no floating-point routine is linked on a core without a floating-point unit. A
/// fixed-point energy is an integer energy in scaled units, annealed with a temperature in
/// the same units.
///
/// Pick a floating-point energy for real-valued objectives and whenever the proposal kernel
/// is asymmetric.
pub trait Energy: Copy + PartialOrd + Sub<Output = Self> {
    /// The temperature type a [`Schedule`](crate::Schedule) must produce for this energy.
    type Temperature: Copy;

    /// The type of the proposal log-probabilities in a [`Proposed`](crate::Proposed) move.
    type LogProbability: LogProbability;

    /// The energy change of a move that changes nothing.
    const ZERO: Self;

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

    /// Decides whether a move with energy change `delta` is accepted at `temperature`.
    ///
    /// Draws from `rng` only if the outcome is open; the exact consumption is documented at
    /// [`decide`] for floating-point and at [`accept_integer`] for integer energies.
    ///
    /// # Errors
    ///
    /// Floating-point energies report what [`log_acceptance`] reports. Integer energies
    /// never fail.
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

            fn is_nan(self) -> bool {
                self.is_nan()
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

/// Implements [`Energy`] for a signed integer type through the integer Metropolis rule.
macro_rules! impl_integer_energy {
    ($integer:ty) => {
        impl Energy for $integer {
            type Temperature = FixedTemperature;
            type LogProbability = Uncorrected;

            const ZERO: Self = 0;

            fn is_nan(self) -> bool {
                false
            }

            fn add_delta(self, delta: Self) -> Self {
                self.saturating_add(delta)
            }

            fn check_temperature(_temperature: FixedTemperature) -> Result<(), Error> {
                Ok(())
            }

            fn accept<R: Rng + ?Sized>(
                delta: Self,
                temperature: FixedTemperature,
                _log_q_forward: Uncorrected,
                _log_q_reverse: Uncorrected,
                rng: &mut R,
            ) -> Result<bool, Error> {
                Ok(accept_integer(i64::from(delta), temperature, rng))
            }
        }
    };
}

impl_float_energy!(f32);
impl_float_energy!(f64);
impl_integer_energy!(i32);
impl_integer_energy!(i64);
