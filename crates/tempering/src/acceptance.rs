//! Acceptance rules: what an annealer does with the energy change of a proposal.

use rand_core::Rng;

use crate::{Energy, Error};

/// Decides whether a proposed move is kept.
///
/// The [`Annealer`](crate::Annealer) is generic over this rule. It defaults to
/// [`Metropolis`], which is simulated annealing. The other rules shipped here turn the same
/// state machine, with the same budgets, best-state tracking and reproducibility, into
/// related local-search methods:
///
/// | Rule | Method | Accepts a move when | Random numbers |
/// |---|---|---|---|
/// | [`Metropolis`] | simulated annealing | Metropolis-Hastings test passes | at most one sample |
/// | [`Threshold`] | threshold accepting | the energy rises by no more than the schedule value | none |
/// | [`Descent`] | hill climbing | the energy does not rise | none |
/// | [`StrictDescent`] | strict hill climbing | the energy falls | none |
///
/// The deterministic rules ignore proposal log-probabilities: they do not sample a
/// distribution, so there is nothing for a Hastings correction to correct.
///
/// Implement the trait for a rule of your own, such as record-to-record travel. A rule may
/// keep state; it is told every decision it makes by being the one that makes it.
pub trait Acceptance<E: Energy> {
    /// Decides whether a move with energy change `delta` is accepted.
    ///
    /// `temperature` is the current value of the annealer's schedule, already checked with
    /// [`Energy::check_temperature`]. All randomness must come from `rng`.
    ///
    /// # Errors
    ///
    /// Implementations report inputs they cannot decide on, typically
    /// [`Error::NonFiniteEnergy`] for a NaN `delta`. The annealer then rolls the trial back
    /// and does not count the step.
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: E,
        temperature: E::Temperature,
        log_q_forward: E::LogProbability,
        log_q_reverse: E::LogProbability,
        rng: &mut R,
    ) -> Result<bool, Error>;
}

/// The Metropolis-Hastings rule of simulated annealing. This is the default.
///
/// Delegates to [`Energy::accept`]: a move is accepted with probability
/// `min(1, exp(-delta / T) · q(x | y) / q(y | x))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Metropolis;

impl<E: Energy> Acceptance<E> for Metropolis {
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: E,
        temperature: E::Temperature,
        log_q_forward: E::LogProbability,
        log_q_reverse: E::LogProbability,
        rng: &mut R,
    ) -> Result<bool, Error> {
        E::accept(delta, temperature, log_q_forward, log_q_reverse, rng)
    }
}

/// Threshold accepting: a move is accepted if it worsens the energy by no more than the
/// current schedule value.
///
/// The deterministic relative of simulated annealing by Dueck and Scheuer. The schedule
/// provides the threshold instead of a temperature, in energy units, and is lowered over the
/// run just like a temperature. No random number is consumed by the decision, and no
/// logarithm is computed, which makes this the cheapest rule that can still leave a local
/// minimum. With a threshold of zero it behaves like [`Descent`].
///
/// See [`Energy::within_threshold`] for the comparison each energy type uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Threshold;

impl<E: Energy> Acceptance<E> for Threshold {
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: E,
        threshold: E::Temperature,
        _log_q_forward: E::LogProbability,
        _log_q_reverse: E::LogProbability,
        _rng: &mut R,
    ) -> Result<bool, Error> {
        refuse_nan(delta)?;

        Ok(delta.within_threshold(threshold))
    }
}

/// Hill climbing: a move is accepted if it does not worsen the energy.
///
/// Moves that leave the energy unchanged are accepted, which lets the search drift across
/// plateaus. The schedule value is ignored. A run ends in a local minimum of the proposal
/// kernel and stays there; use
/// [`AnnealState::steps_since_best`](crate::AnnealState::steps_since_best) to notice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Descent;

impl<E: Energy> Acceptance<E> for Descent {
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: E,
        _temperature: E::Temperature,
        _log_q_forward: E::LogProbability,
        _log_q_reverse: E::LogProbability,
        _rng: &mut R,
    ) -> Result<bool, Error> {
        refuse_nan(delta)?;

        Ok(delta <= E::ZERO)
    }
}

/// Strict hill climbing: a move is accepted only if it improves the energy.
///
/// Unlike [`Descent`] the state never changes without progress, so every accepted move is a
/// new best. The search cannot cross a plateau.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrictDescent;

impl<E: Energy> Acceptance<E> for StrictDescent {
    fn accept<R: Rng + ?Sized>(
        &mut self,
        delta: E,
        _temperature: E::Temperature,
        _log_q_forward: E::LogProbability,
        _log_q_reverse: E::LogProbability,
        _rng: &mut R,
    ) -> Result<bool, Error> {
        refuse_nan(delta)?;

        Ok(delta < E::ZERO)
    }
}

/// Reports a NaN energy change, which no comparison can decide.
fn refuse_nan<E: Energy>(delta: E) -> Result<(), Error> {
    if delta.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Acceptance, Descent, Metropolis, StrictDescent, Threshold};
    use crate::rng::SplitMix64;
    use crate::{Error, FixedLogProbability, FixedTemperature};

    /// Decides a float move with a symmetric kernel under `rule`.
    fn decide<A: Acceptance<f64>>(mut rule: A, delta: f64, value: f64) -> Result<bool, Error> {
        rule.accept(delta, value, 0.0, 0.0, &mut SplitMix64::new(1))
    }

    /// Decides an integer move with a symmetric kernel under `rule`.
    fn decide_integer<A: Acceptance<i32>>(mut rule: A, delta: i32, raw: u64) -> bool {
        let zero = FixedLogProbability::ZERO;
        let value = FixedTemperature::from_bits(raw);

        rule.accept(delta, value, zero, zero, &mut SplitMix64::new(1))
            .unwrap()
    }

    /// The threshold is inclusive and independent of chance.
    #[test]
    fn threshold_accepts_up_to_the_schedule_value() {
        assert_eq!(decide(Threshold, 2.0, 2.0), Ok(true));
        assert_eq!(decide(Threshold, 2.5, 2.0), Ok(false));
        assert_eq!(decide(Threshold, -9.0, 0.0), Ok(true));
        assert_eq!(decide(Threshold, 0.0, 0.0), Ok(true));
        assert_eq!(decide(Threshold, f64::INFINITY, 1.0e300), Ok(false));
    }

    /// For integer energies the fractional part of the threshold cannot admit a whole unit.
    #[test]
    fn integer_threshold_compares_in_fixed_point() {
        assert!(decide_integer(Threshold, 3, 3 << 16));
        assert!(decide_integer(Threshold, 3, (3 << 16) + 0xFFFF));
        assert!(!decide_integer(Threshold, 4, (3 << 16) + 0xFFFF));
        assert!(decide_integer(Threshold, 0, 0));
        assert!(decide_integer(Threshold, i32::MIN, 0));
        assert!(!decide_integer(Threshold, 1, 0xFFFF));
    }

    /// Descent accepts ties, strict descent does not, and neither looks at the schedule.
    #[test]
    fn descent_rules_differ_on_ties_only() {
        for value in [0.0, 1.0e9] {
            assert_eq!(decide(Descent, -1.0, value), Ok(true));
            assert_eq!(decide(Descent, 0.0, value), Ok(true));
            assert_eq!(decide(Descent, 1.0e-12, value), Ok(false));
            assert_eq!(decide(StrictDescent, -1.0, value), Ok(true));
            assert_eq!(decide(StrictDescent, 0.0, value), Ok(false));
            assert_eq!(decide(StrictDescent, 1.0, value), Ok(false));
        }

        assert!(decide_integer(Descent, 0, 5 << 16));
        assert!(!decide_integer(StrictDescent, 0, 5 << 16));
    }

    /// A NaN energy change is reported by every rule.
    #[test]
    fn nan_is_reported_by_every_rule() {
        assert_eq!(
            decide(Metropolis, f64::NAN, 1.0),
            Err(Error::NonFiniteEnergy)
        );
        assert_eq!(
            decide(Threshold, f64::NAN, 1.0),
            Err(Error::NonFiniteEnergy)
        );
        assert_eq!(decide(Descent, f64::NAN, 1.0), Err(Error::NonFiniteEnergy));
        assert_eq!(
            decide(StrictDescent, f64::NAN, 1.0),
            Err(Error::NonFiniteEnergy)
        );
    }
}
