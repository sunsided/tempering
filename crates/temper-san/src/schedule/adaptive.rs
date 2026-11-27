//! A cooling schedule that steers the temperature by the observed acceptance rate.

use crate::{Decision, Error, Real, Schedule};

#[cfg(feature = "serde")]
mod persist;

/// Adaptive cooling after Lam and Delosme, in the simplified form by Swartz.
///
/// Instead of following a fixed curve, this schedule watches how many proposals are
/// accepted and moves the temperature so that the acceptance rate follows a target profile
/// over the run:
///
/// ```text
/// progress      target acceptance rate
/// 0 % - 15 %    falls from 100 % to 44 %
/// 15 % - 65 %   stays at 44 %
/// 65 % - 100 %  falls from 44 % to 0.1 %
/// ```
///
/// After every decision the smoothed acceptance rate is compared with the target. If the
/// run accepts too much the temperature is lowered by a small factor, otherwise it is
/// raised. The one parameter that matters is the total number of steps; the initial
/// temperature is only a starting point that the controller corrects within a few hundred
/// proposals. That removes the usual trial and error for the temperature range, which
/// depends on the scale of the energy and on the proposal kernel.
///
/// # Determinism
///
/// The temperature is a function of the sequence of decisions, and nothing else. A run
/// still takes the same path no matter how it is sliced into budgets. Unlike the other
/// schedules it is not a function of the step index alone: the `step` argument of
/// [`temperature`](Schedule::temperature) is ignored and the current value is returned.
///
/// # Cost
///
/// One exponential per decision while the target is moving, from `libm`.
///
/// # Examples
///
/// ```
/// use temper_san::{Decision, LamSwartz, Schedule};
///
/// let mut cooling = LamSwartz::new(1.0_f64, 100_000)?;
///
/// // A run that rejects everything is too cold for the early target: the schedule heats.
/// for step in 0..1_000 {
///     cooling.observe(Decision { step, accepted: false, worsening: false });
/// }
///
/// assert!(cooling.temperature(1_000) > 1.0);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::LamSwartzParts<S>",
        bound(deserialize = "S: Real + serde::Deserialize<'de>")
    )
)]
pub struct LamSwartz<S> {
    /// The current temperature. Finite and positive.
    temperature: S,
    /// Number of steps the target profile is stretched over. Not zero.
    total_steps: u64,
    /// Exponentially smoothed acceptance rate, between zero and one.
    rate: S,
    /// Factor applied to the temperature per decision, slightly below one.
    cooling: S,
    /// Weight of the newest decision in the smoothed rate.
    smoothing: S,
}

impl<S: Real> LamSwartz<S> {
    /// Creates the schedule with Swartz's constants: the temperature changes by 0.1 % per
    /// decision and the acceptance rate is smoothed over about 500 decisions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `initial` is finite and positive and
    /// `total_steps` is not zero.
    pub fn new(initial: S, total_steps: u64) -> Result<Self, Error> {
        Self::with_response(initial, total_steps, 1_000, 500)
    }

    /// Creates the schedule with a custom response.
    ///
    /// The temperature changes by a factor of `1 - 1 / adjustment` per decision, and the
    /// acceptance rate is an exponential average with a weight of `1 / window` for the
    /// newest decision. Smaller values react faster and track the target more noisily. For
    /// runs of only a few thousand steps, values around a tenth of the defaults keep the
    /// controller fast enough to follow the profile.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless `initial` is finite and positive,
    /// `total_steps` and `window` are not zero, and `adjustment` is at least two.
    pub fn with_response(
        initial: S,
        total_steps: u64,
        adjustment: u32,
        window: u32,
    ) -> Result<Self, Error> {
        let initial_ok = initial.is_finite() && initial > S::ZERO;

        if !initial_ok || total_steps == 0 || adjustment < 2 || window == 0 {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            temperature: initial,
            total_steps,
            rate: S::ONE,
            cooling: S::ONE - S::ONE / S::from_count(u64::from(adjustment)),
            smoothing: S::ONE / S::from_count(u64::from(window)),
        })
    }

    /// Returns the smoothed acceptance rate the controller currently sees.
    #[must_use]
    pub const fn acceptance_rate(&self) -> S {
        self.rate
    }

    /// Returns the acceptance rate the controller aims for after `decided` decisions.
    #[must_use]
    pub fn target_rate(&self, decided: u64) -> S {
        let progress =
            S::from_count(decided.min(self.total_steps)) / S::from_count(self.total_steps);

        target_profile(progress)
    }

    /// Moves the temperature one notch toward the target and keeps it finite and positive.
    fn adjust(&mut self, target: S) {
        let adjusted = if self.rate > target {
            self.temperature * self.cooling
        } else {
            self.temperature / self.cooling
        };

        if adjusted.is_finite() && adjusted > S::ZERO {
            self.temperature = adjusted;
        }
    }
}

impl<S: Real> Schedule<S> for LamSwartz<S> {
    fn temperature(&self, _step: u64) -> S {
        self.temperature
    }

    fn observe(&mut self, decision: Decision) {
        let outcome = if decision.accepted { S::ONE } else { S::ZERO };
        self.rate = self.rate + (outcome - self.rate) * self.smoothing;

        let target = self.target_rate(decision.step.saturating_add(1));
        self.adjust(target);
    }
}

/// Returns the target acceptance rate at `progress`, a fraction of the run in `[0, 1]`.
fn target_profile<S: Real>(progress: S) -> S {
    let plateau = ratio::<S>(44, 100);
    let warm_up_end = ratio::<S>(15, 100);
    let plateau_end = ratio::<S>(65, 100);

    if progress < warm_up_end {
        let decay = power(S::from_count(560), -(progress / warm_up_end));

        plateau + (S::ONE - plateau) * decay
    } else if progress < plateau_end {
        plateau
    } else {
        let phase = (progress - plateau_end) / (S::ONE - plateau_end);

        plateau * power(S::from_count(440), -phase)
    }
}

/// Returns `numerator / denominator` as a real number.
fn ratio<S: Real>(numerator: u64, denominator: u64) -> S {
    S::from_count(numerator) / S::from_count(denominator)
}

/// Returns `base^exponent` for a positive `base`.
fn power<S: Real>(base: S, exponent: S) -> S {
    (exponent * base.ln()).exp()
}

#[cfg(test)]
mod tests {
    use super::{LamSwartz, target_profile};
    use crate::{Decision, Error, Schedule};

    /// Feeds `count` decisions with the given outcome, starting at `first`.
    fn feed(schedule: &mut LamSwartz<f64>, first: u64, count: u64, accepted: bool) {
        for step in first..first + count {
            schedule.observe(Decision {
                step,
                accepted,
                worsening: accepted,
            });
        }
    }

    /// The profile starts at one, rests at 0.44 and ends at 0.001.
    #[test]
    fn target_profile_has_three_phases() {
        assert!((target_profile(0.0_f64) - 1.0).abs() < 1.0e-12);
        assert!((target_profile(0.15_f64) - 0.44).abs() < 1.0e-12);
        assert!((target_profile(0.4_f64) - 0.44).abs() < 1.0e-12);
        assert!((target_profile(1.0_f64) - 0.001).abs() < 1.0e-12);
        assert!(target_profile(0.05_f64) > target_profile(0.1_f64));
        assert!(target_profile(0.8_f32) > target_profile(0.9_f32));
    }

    /// Too many acceptances cool the schedule, too few heat it.
    #[test]
    fn temperature_moves_against_the_error() {
        let mut eager = LamSwartz::new(5.0_f64, 1_000_000).unwrap();
        feed(&mut eager, 500_000, 200, true);
        assert!(eager.temperature(0) < 5.0);
        assert!(eager.acceptance_rate() > 0.99);

        let mut reluctant = LamSwartz::new(5.0_f64, 1_000_000).unwrap();
        feed(&mut reluctant, 500_000, 2_000, false);
        assert!(reluctant.temperature(0) > 5.0);
        assert!(reluctant.acceptance_rate() < 0.05);
    }

    /// The temperature stays finite and positive under any feedback.
    #[test]
    fn temperature_stays_finite_and_positive() {
        let mut hot = LamSwartz::with_response(1.0e300_f64, 10, 2, 1).unwrap();
        feed(&mut hot, 0, 5_000, false);
        assert!(hot.temperature(0).is_finite());

        let mut cold = LamSwartz::with_response(1.0e-300_f64, 10, 2, 1).unwrap();
        feed(&mut cold, 0, 5_000, true);
        assert!(cold.temperature(0) > 0.0);
    }

    /// Parameters without a meaning are refused.
    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(LamSwartz::new(0.0_f32, 10), Err(Error::InvalidParameter));
        assert_eq!(LamSwartz::new(f32::NAN, 10), Err(Error::InvalidParameter));
        assert_eq!(LamSwartz::new(1.0_f32, 0), Err(Error::InvalidParameter));
        assert_eq!(
            LamSwartz::with_response(1.0_f32, 10, 1, 500),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            LamSwartz::with_response(1.0_f32, 10, 1_000, 0),
            Err(Error::InvalidParameter)
        );
    }
}
