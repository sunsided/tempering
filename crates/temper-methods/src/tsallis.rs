//! Generalized simulated annealing after Tsallis and Stariolo.
//!
//! Three parts that plug into the `temper-san` [`Annealer`](temper_san::Annealer):
//!
//! - [`Tsallis`]: the generalized acceptance rule with parameter `q_a`. For `q_a < 1`
//!   uphill moves beyond a cut-off are never accepted, which makes the late run far
//!   cheaper to decide than Metropolis; `q_a = 1` is Metropolis.
//! - [`TsallisSchedule`]: the fast cooling `T(t) = T₀ (2^{q_v−1} − 1) / ((1 + t)^{q_v−1} − 1)`
//!   that the visiting distribution of index `q_v` permits.
//! - [`TsallisVisit`]: the visiting distribution itself, a heavy-tailed jump for
//!   continuous coordinates that interpolates between Gaussian (`q_v → 1`) and Cauchy
//!   (`q_v = 2`) steps and widens with the temperature.
//!
//! Together they are generalized simulated annealing (GSA) as in `scipy`'s
//! `dual_annealing`, without its local search; follow a run with a hill climber or
//! [`BasinHopping`](crate::BasinHopping) for that. Floating-point energies only.

mod visit;

use rand_core::Rng;
use temper_core::Error;
use temper_moves::Float;
use temper_san::{Acceptance, Energy, Real, Schedule, decide};

pub use visit::TsallisVisit;

/// The generalized acceptance rule of Tsallis statistics.
///
/// A move that does not worsen the energy is accepted. A worsening `Δ > 0` at
/// temperature `T` is accepted with probability
///
/// `p = [1 − (1 − q_a) Δ / T]^{1 / (1 − q_a)}`,
///
/// which is zero once the bracket is no longer positive (for `q_a < 1`) and tends to the
/// Metropolis probability `exp(−Δ / T)` as `q_a → 1`. Proposal log-probabilities are
/// ignored: the rule is a heuristic and not a sampler of a known distribution.
///
/// Draws at most one sample, see [`decide`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tsallis<F> {
    /// The acceptance index `q_a`. Finite.
    q_a: F,
}

impl<F: Float> Tsallis<F> {
    /// Creates the rule with acceptance index `q_a`. `scipy` uses `−5` by default.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `q_a` is not finite.
    pub fn new(q_a: F) -> Result<Self, Error> {
        if !q_a.is_finite() {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { q_a })
    }

    /// Returns the acceptance index.
    #[must_use]
    pub const fn q_a(&self) -> F {
        self.q_a
    }

    /// Returns the natural logarithm of the acceptance probability of a worsening `delta`.
    ///
    /// `delta` is positive and finite and `temperature` positive.
    #[must_use]
    pub fn log_probability(&self, delta: F, temperature: F) -> F {
        let one_minus_q = F::ONE - self.q_a;

        if one_minus_q == <F as Real>::ZERO {
            return -delta / temperature;
        }

        let bracket = F::ONE - one_minus_q * delta / temperature;

        if bracket <= <F as Real>::ZERO {
            return F::NEG_INFINITY;
        }

        bracket.ln() / one_minus_q
    }
}

impl<F> Acceptance<F> for Tsallis<F>
where
    F: Float + Energy<Temperature = F>,
{
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: F,
        temperature: F,
        _log_q_forward: F::LogProbability,
        _log_q_reverse: F::LogProbability,
        rng: &mut R,
    ) -> Result<bool, Error> {
        if <F as Real>::is_nan(delta) {
            return Err(Error::NonFiniteEnergy);
        }

        if delta <= <F as Real>::ZERO {
            return Ok(true);
        }

        if delta == F::INFINITY || temperature == <F as Real>::ZERO {
            return Ok(false);
        }

        Ok(decide(self.log_probability(delta, temperature), rng))
    }
}

/// The cooling schedule of generalized simulated annealing.
///
/// `T(step) = T₀ (2^{q_v−1} − 1) / ((2 + step)^{q_v−1} − 1)`: the first proposal is
/// decided at `T₀`, and the temperature then falls like `step^{1−q_v}`, much faster than
/// the logarithmic schedule that classical annealing needs for its convergence guarantee.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsallisSchedule<F> {
    /// Temperature of the first proposal. Positive and finite.
    initial: F,
    /// Visiting index minus one, in `(0, 2)`.
    q_v_minus_one: F,
    /// `2^{q_v−1} − 1`, the numerator shared by every step.
    numerator: F,
}

impl<F: Float> TsallisSchedule<F> {
    /// Creates the schedule from the initial temperature and the visiting index `q_v`.
    ///
    /// `scipy` uses `T₀ = 5230` and `q_v = 2.62` by default.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `initial` is not positive and finite or `q_v`
    /// is not in the open interval `(1, 3)`.
    pub fn new(initial: F, q_v: F) -> Result<Self, Error> {
        let three = F::from_f64(3.0);
        let valid_initial = initial.is_finite() && initial > <F as Real>::ZERO;
        let valid_q_v = q_v > F::ONE && q_v < three;

        if !(valid_initial && valid_q_v) {
            return Err(Error::InvalidParameter);
        }

        let q_v_minus_one = q_v - F::ONE;

        Ok(Self {
            initial,
            q_v_minus_one,
            numerator: F::TWO.powf(q_v_minus_one) - F::ONE,
        })
    }

    /// Returns the temperature of the first proposal.
    #[must_use]
    pub const fn initial(&self) -> F {
        self.initial
    }

    /// Returns the visiting index `q_v`.
    #[must_use]
    pub fn q_v(&self) -> F {
        self.q_v_minus_one + F::ONE
    }
}

impl<F: Float> Schedule<F> for TsallisSchedule<F> {
    fn temperature(&self, step: u64) -> F {
        let time = F::from_count(step) + F::TWO;

        self.initial * self.numerator / (time.powf(self.q_v_minus_one) - F::ONE)
    }
}

#[cfg(test)]
mod tests {
    use temper_san::{Acceptance, Schedule};

    use super::{Tsallis, TsallisSchedule};

    /// With `q_a` near one the rule approaches Metropolis.
    #[test]
    fn near_one_is_metropolis() {
        let rule = Tsallis::new(1.0 - 1e-9).unwrap();
        let exact = Tsallis::new(1.0).unwrap();

        assert!((rule.log_probability(2.0, 4.0) - (-0.5_f64)).abs() < 1e-6);
        assert_eq!(exact.log_probability(2.0, 4.0), -0.5);
    }

    /// Negative `q_a` cuts off large worsenings completely.
    #[test]
    fn negative_index_cuts_off() {
        let rule = Tsallis::new(-5.0_f64).unwrap();

        assert!(rule.log_probability(0.1, 1.0).is_finite());
        assert_eq!(rule.log_probability(1.0, 1.0), f64::NEG_INFINITY);
    }

    /// Improvements are accepted without a draw, forbidden moves are refused.
    #[test]
    fn decisions_on_the_edges() {
        let mut rule = Tsallis::new(-5.0_f64).unwrap();
        let mut rng = temper_san::rng::SplitMix64::new(1);

        assert!(rule.accept(-1.0, 1.0, 0.0, 0.0, &mut rng).unwrap());
        assert!(!rule.accept(f64::INFINITY, 1.0, 0.0, 0.0, &mut rng).unwrap());
        assert!(!rule.accept(1.0, 0.0, 0.0, 0.0, &mut rng).unwrap());
        assert!(rule.accept(f64::NAN, 1.0, 0.0, 0.0, &mut rng).is_err());
    }

    /// The schedule starts at its initial temperature and decreases.
    #[test]
    fn schedule_starts_at_initial_and_cools() {
        let schedule = TsallisSchedule::new(100.0_f64, 2.62).unwrap();

        assert!((schedule.temperature(0) - 100.0).abs() < 1e-9);
        assert!(schedule.temperature(10) < schedule.temperature(9));
        assert!(TsallisSchedule::new(1.0_f64, 3.0).is_err());
        assert!(TsallisSchedule::new(0.0_f64, 2.0).is_err());
    }
}
