//! Ingber's adaptive simulated annealing (ASA, formerly very fast simulated re-annealing).
//!
//! ASA anneals a point in a box `[Aᵢ, Bᵢ]` of `D` real parameters and gives every
//! parameter its own temperature:
//!
//! - **Generating.** Parameter `i` jumps by `yᵢ (Bᵢ − Aᵢ)` with
//!   `yᵢ = sgn(u − ½) Tᵢ [(1 + 1/Tᵢ)^{|2u − 1|} − 1]` for a uniform `u`, redrawn until the
//!   new value lies inside the box. The distribution is sharply peaked with long tails, and
//!   it allows the exponential cooling `Tᵢ(kᵢ) = T₀ᵢ exp(−cᵢ kᵢ^{Q/D})` where classical
//!   annealing needs a logarithmic one. See [`AsaProposal`].
//! - **Accepting.** Metropolis at a separate acceptance temperature
//!   `T(k) = T₀ exp(−c k^{Q/D})` that cools with the number `k` of accepted points. See
//!   [`AsaSchedule`].
//! - **Re-annealing.** Every `interval` steps the sensitivity `sᵢ = |∂E/∂xᵢ|` of each
//!   parameter is estimated by a finite difference. Insensitive parameters are heated:
//!   `Tᵢ ← min(T₀ᵢ, Tᵢ · s_max / sᵢ)`, and their annealing time `kᵢ` is reset to match. The
//!   search then keeps exploring the directions in which the energy is flat. See [`Asa`].
//!
//! `Q` is Ingber's quenching factor: one is the schedule with the convergence argument,
//! larger values cool faster. Re-annealing of the acceptance temperature, Ingber's
//! `Reanneal_Cost`, is not implemented; only parameter temperatures are re-annealed.

use rand_core::Rng;
use temper_core::{Budget, Error, Progress, StopReason, Work};
use temper_moves::{Float, Point, Shift};
use temper_san::{
    Annealer, BestTracker, Decision, Energy, EnergyOnly, Proposal, Real, Schedule, Symmetric,
    TransactionalProblem,
};

/// Draws of the generating distribution before a parameter that keeps leaving the box
/// stays where it is.
const MAX_REDRAWS: u32 = 64;

/// Returns the decay constant `c` with which `T₀ exp(−c k^exponent)` reaches `final_`
/// after an annealing time of `time`.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] unless `0 < final_ < initial`, `time > 0` and
/// `exponent > 0`, all finite.
pub fn decay_for<F: Float>(initial: F, final_: F, time: F, exponent: F) -> Result<F, Error> {
    let ordered = final_ > <F as Real>::ZERO && final_ < initial && initial.is_finite();
    let positive = time > <F as Real>::ZERO
        && time.is_finite()
        && exponent > <F as Real>::ZERO
        && exponent.is_finite();

    if !(ordered && positive) {
        return Err(Error::InvalidParameter);
    }

    Ok((initial / final_).ln() / time.powf(exponent))
}

/// The cooling `T(k) = T₀ exp(−c k^exponent)` that ASA uses for every temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cooling<F> {
    /// Temperature at time zero. Positive and finite.
    initial: F,
    /// Decay constant `c`. Positive and finite.
    decay: F,
    /// Exponent `Q / D` of the annealing time. Positive and finite.
    exponent: F,
}

impl<F: Float> Cooling<F> {
    /// Returns the temperature at annealing time `time`.
    fn at(&self, time: F) -> F {
        self.initial * (-self.decay * time.powf(self.exponent)).exp()
    }

    /// Returns the annealing time at which the temperature is `temperature`, at most
    /// [`initial`](Self::initial).
    fn time_of(&self, temperature: F) -> F {
        let ratio = (self.initial / temperature).ln() / self.decay;

        if ratio > <F as Real>::ZERO {
            ratio.powf(F::ONE / self.exponent)
        } else {
            <F as Real>::ZERO
        }
    }
}

/// Checks a cooling's parameters.
fn cooling<F: Float>(initial: F, decay: F, exponent: F) -> Result<Cooling<F>, Error> {
    let all_positive = [initial, decay, exponent]
        .iter()
        .all(|&value| value.is_finite() && value > <F as Real>::ZERO);

    if !all_positive {
        return Err(Error::InvalidParameter);
    }

    Ok(Cooling {
        initial,
        decay,
        exponent,
    })
}

/// The acceptance temperature of ASA: it cools with the number of accepted points.
///
/// The step index the annealer passes is ignored; [`Schedule::observe`] counts the
/// accepted proposals instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsaSchedule<F> {
    /// The cooling over the accepted count.
    cooling: Cooling<F>,
    /// Accepted proposals so far.
    accepted: u64,
}

impl<F: Float> AsaSchedule<F> {
    /// Creates the schedule `T(k) = initial · exp(−decay · k^exponent)`.
    ///
    /// Ingber's exponent is `Q / D` for `D` parameters and quenching factor `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] unless all three values are positive and
    /// finite.
    pub fn new(initial: F, decay: F, exponent: F) -> Result<Self, Error> {
        Ok(Self {
            cooling: cooling(initial, decay, exponent)?,
            accepted: 0,
        })
    }

    /// Returns the number of accepted proposals the temperature is at.
    #[must_use]
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }
}

impl<F: Float> Schedule<F> for AsaSchedule<F> {
    fn temperature(&self, _step: u64) -> F {
        self.cooling.at(F::from_count(self.accepted))
    }

    fn observe(&mut self, decision: Decision) {
        self.accepted += u64::from(decision.accepted);
    }
}

/// The generating distribution of ASA, with one temperature per parameter.
///
/// Every proposal moves all `D` parameters and then advances each parameter's annealing
/// time by one. Each parameter draws one word per attempt, and at most
/// `MAX_REDRAWS` (64) attempts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsaProposal<'b, F, const D: usize> {
    /// The box `[Aᵢ, Bᵢ]` of each parameter. Finite and ordered.
    bounds: &'b [(F, F); D],
    /// The cooling of each parameter's temperature.
    coolings: [Cooling<F>; D],
    /// Annealing time `kᵢ` of each parameter; real-valued because re-annealing resets it.
    times: [F; D],
}

impl<'b, F: Float, const D: usize> AsaProposal<'b, F, D> {
    /// Creates the distribution over `bounds` with the same cooling for every parameter:
    /// `Tᵢ(k) = initial · exp(−decay · k^exponent)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if an interval is not finite and ordered or a
    /// cooling parameter is not positive and finite.
    pub fn new(bounds: &'b [(F, F); D], initial: F, decay: F, exponent: F) -> Result<Self, Error> {
        let valid_bounds = bounds
            .iter()
            .all(|&(low, high)| low.is_finite() && high.is_finite() && low <= high);

        if !valid_bounds {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            bounds,
            coolings: [cooling(initial, decay, exponent)?; D],
            times: [<F as Real>::ZERO; D],
        })
    }

    /// Returns the current temperature of every parameter.
    #[must_use]
    pub fn temperatures(&self) -> [F; D] {
        core::array::from_fn(|index| self.coolings[index].at(self.times[index]))
    }

    /// Returns the box of every parameter.
    #[must_use]
    pub const fn bounds(&self) -> &'b [(F, F); D] {
        self.bounds
    }

    /// Heats every parameter in inverse proportion to its sensitivity.
    ///
    /// `sensitivities[i]` estimates `|∂E/∂xᵢ|`. A parameter with sensitivity `sᵢ > 0`
    /// gets the temperature `min(T₀ᵢ, Tᵢ · s_max / sᵢ)` and the annealing time that
    /// belongs to it. A parameter with zero or non-finite sensitivity is left alone.
    pub fn reanneal(&mut self, sensitivities: &[F; D]) {
        let largest = sensitivities
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(
                <F as Real>::ZERO,
                |max, value| if value > max { value } else { max },
            );

        if largest <= <F as Real>::ZERO {
            return;
        }

        let temperatures = self.temperatures();

        for (index, &sensitivity) in sensitivities.iter().enumerate() {
            if !(sensitivity.is_finite() && sensitivity > <F as Real>::ZERO) {
                continue;
            }

            let cooling = self.coolings[index];
            let heated = temperatures[index] * largest / sensitivity;
            let capped = if heated < cooling.initial {
                heated
            } else {
                cooling.initial
            };
            self.times[index] = cooling.time_of(capped);
        }
    }

    /// Draws a new value for parameter `index` and advances its annealing time.
    fn generate<R: Rng + ?Sized>(&mut self, index: usize, from: F, rng: &mut R) -> F {
        let temperature = self.coolings[index].at(self.times[index]);
        let (low, high) = self.bounds[index];
        self.times[index] = self.times[index] + F::ONE;

        for _ in 0..MAX_REDRAWS {
            let u = F::unit(rng);
            let magnitude = temperature
                * ((F::ONE + F::ONE / temperature).powf((F::TWO * u - F::ONE).abs()) - F::ONE);
            let jump = if u < F::HALF { -magnitude } else { magnitude };
            let to = from + jump * (high - low);

            if to >= low && to <= high {
                return to;
            }
        }

        from
    }
}

impl<P, F, const D: usize> Proposal<P> for AsaProposal<'_, F, D>
where
    F: Float,
    P: Point<F> + TransactionalProblem + ?Sized,
    P::Move: From<Shift<F, D>>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let from: [F; D] = core::array::from_fn(|index| problem.coordinate(index));
        let to = core::array::from_fn(|index| self.generate(index, from[index], rng));

        Shift { from, to }.into()
    }
}

/// A resumable ASA run: an annealer with the ASA schedule and proposal, re-annealed at a
/// fixed step interval.
///
/// The re-annealing points depend on the step count only, so a run is still independent
/// of how it is sliced into budgets. A re-annealing costs `D` evaluations and their work
/// units, charged like a proposal; if it does not fit, it is attempted again on the next
/// call.
pub struct Asa<'b, P, F, const D: usize, B = EnergyOnly>
where
    P: TransactionalProblem<Energy = F>,
    F: Float + Energy<Temperature = F, LogProbability = F>,
{
    /// The annealer. Always `Some` between calls; taken out only to change its step limit.
    annealer: Option<Annealer<P, AsaSchedule<F>, B>>,
    /// The generating distribution.
    proposal: Symmetric<AsaProposal<'b, F, D>>,
    /// Steps between two re-annealings. Positive.
    interval: u64,
    /// Finite-difference step in units of each parameter's range.
    epsilon: F,
    /// Total number of steps after which the run is complete; `None` for no limit.
    step_limit: Option<u64>,
    /// Whether the re-annealing at the current step is still to be done.
    reanneal_due: bool,
    /// Re-annealings done so far.
    reanneals: u64,
}

impl<'b, P, F, const D: usize> Asa<'b, P, F, D, EnergyOnly>
where
    P: TransactionalProblem<Energy = F> + Point<F>,
    P::Move: From<Shift<F, D>>,
    F: Float + Energy<Temperature = F, LogProbability = F>,
{
    /// Creates a run that re-anneals every `interval` steps with finite differences of
    /// `epsilon` times each parameter's range, and tracks the best energy only.
    ///
    /// # Errors
    ///
    /// See [`with_tracker`](Self::with_tracker).
    pub fn new(
        schedule: AsaSchedule<F>,
        proposal: AsaProposal<'b, F, D>,
        interval: u64,
        epsilon: F,
        problem: &P,
    ) -> Result<Self, Error> {
        Self::with_tracker(schedule, proposal, interval, epsilon, problem, EnergyOnly)
    }
}

impl<'b, P, F, const D: usize, B> Asa<'b, P, F, D, B>
where
    P: TransactionalProblem<Energy = F> + Point<F>,
    P::Move: From<Shift<F, D>>,
    F: Float + Energy<Temperature = F, LogProbability = F>,
    B: BestTracker<P>,
{
    /// Creates a run with a custom best-state tracker.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if `interval` is zero or `epsilon` is not in `(0, 1)`.
    /// - [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_tracker(
        schedule: AsaSchedule<F>,
        proposal: AsaProposal<'b, F, D>,
        interval: u64,
        epsilon: F,
        problem: &P,
        best: B,
    ) -> Result<Self, Error> {
        if interval == 0 || !(epsilon > <F as Real>::ZERO && epsilon < F::ONE) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            annealer: Some(Annealer::with_tracker(schedule, problem, best)?),
            proposal: Symmetric(proposal),
            interval,
            epsilon,
            step_limit: None,
            reanneal_due: false,
            reanneals: 0,
        })
    }

    /// Ends the run after `limit` proposals in total.
    #[must_use]
    pub const fn with_step_limit(mut self, limit: u64) -> Self {
        self.step_limit = Some(limit);
        self
    }

    /// Returns the annealer, for its state, schedule and best-state tracker.
    ///
    /// # Panics
    ///
    /// Never: the annealer is only taken out within a call.
    #[must_use]
    pub const fn annealer(&self) -> &Annealer<P, AsaSchedule<F>, B> {
        match &self.annealer {
            Some(annealer) => annealer,
            None => panic!("the annealer is put back before every call returns"),
        }
    }

    /// Returns the generating distribution, for its parameter temperatures.
    #[must_use]
    pub const fn proposal(&self) -> &AsaProposal<'b, F, D> {
        &self.proposal.0
    }

    /// Returns the number of re-annealings done so far.
    #[must_use]
    pub const fn reanneals(&self) -> u64 {
        self.reanneals
    }

    /// Returns `true` once the step limit, if any, has been reached.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.step_limit
            .is_some_and(|limit| self.annealer().state().step >= limit)
    }

    /// Anneals and re-anneals until the budget or the step limit stops the run.
    ///
    /// # Errors
    ///
    /// What [`Annealer::advance`] reports, and [`Error::NonFiniteEnergy`] if a
    /// finite-difference evaluation of a re-annealing is NaN.
    pub fn advance<R: Rng + ?Sized>(
        &mut self,
        problem: &mut P,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            if self.reanneal_due {
                let Some(cost) = self.reanneal(problem, budget)? else {
                    break StopReason::BudgetExhausted;
                };

                budget.charge(cost)?;
                spent = spent.saturating_add(cost);
                continue;
            }

            let boundary = self.next_boundary();
            let progress = self.anneal_until(boundary, problem, rng, budget)?;
            spent = spent.saturating_add(progress.spent);

            if progress.stop != StopReason::Completed {
                break progress.stop;
            }

            self.reanneal_due = self.step_limit.is_none_or(|limit| boundary < limit);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Returns the step at which the next re-annealing is due, capped at the step limit.
    fn next_boundary(&self) -> u64 {
        let step = self.annealer().state().step;
        let boundary = (step / self.interval + 1).saturating_mul(self.interval);

        self.step_limit
            .map_or(boundary, |limit| boundary.min(limit))
    }

    /// Advances the annealer until step `boundary` or until the budget stops it.
    fn anneal_until<R: Rng + ?Sized>(
        &mut self,
        boundary: u64,
        problem: &mut P,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        let annealer = self
            .annealer
            .take()
            .expect("the annealer is put back before every call returns");
        let annealer = self.annealer.insert(annealer.with_step_limit(boundary));

        annealer.advance(problem, &mut self.proposal, rng, budget)
    }

    /// Estimates every parameter's sensitivity and re-anneals the proposal.
    ///
    /// Returns the cost, or `None` if it does not fit into `budget`; the evaluations are
    /// then repeated by the next call.
    fn reanneal(&mut self, problem: &mut P, budget: &Budget) -> Result<Option<Work>, Error> {
        let from: [F; D] = core::array::from_fn(|index| problem.coordinate(index));
        let mut sensitivities = [<F as Real>::ZERO; D];
        let mut cost = Work::ZERO;

        for (index, sensitivity) in sensitivities.iter_mut().enumerate() {
            let (slope, work_units) = self.slope(problem, &from, index)?;
            *sensitivity = slope;
            cost = cost.saturating_add(Work::new(0, 1, work_units.max(1)));
        }

        if !budget.can_afford(cost) {
            return Ok(None);
        }

        self.proposal.0.reanneal(&sensitivities);
        self.reanneal_due = false;
        self.reanneals += 1;

        Ok(Some(cost))
    }

    /// Returns `|∂E/∂x_index|` by a one-sided finite difference, and its work units.
    fn slope(&self, problem: &mut P, from: &[F; D], index: usize) -> Result<(F, u64), Error> {
        let (low, high) = self.proposal.0.bounds()[index];
        let step = self.epsilon * (high - low);
        let mut to = *from;
        to[index] = if from[index] + step <= high {
            from[index] + step
        } else {
            from[index] - step
        };

        let (trial, evaluation) = problem.begin(&Shift { from: *from, to }.into());
        problem.rollback(trial);

        if <F as Real>::is_nan(evaluation.delta) {
            return Err(Error::NonFiniteEnergy);
        }

        let slope = if step > <F as Real>::ZERO {
            evaluation.delta.abs() / step
        } else {
            <F as Real>::ZERO
        };

        Ok((slope, evaluation.work_units))
    }
}

#[cfg(test)]
mod tests {
    use super::{AsaProposal, AsaSchedule, Cooling, decay_for};
    use temper_san::{Decision, Schedule};

    /// The decay constant reaches the final temperature at the given time.
    #[test]
    fn decay_reaches_the_final_temperature() {
        let decay = decay_for(10.0_f64, 0.01, 1_000.0, 0.5).unwrap();
        let cooling = Cooling {
            initial: 10.0,
            decay,
            exponent: 0.5,
        };

        assert!((cooling.at(1_000.0) - 0.01).abs() < 1e-12);
        assert!((cooling.time_of(0.01) - 1_000.0).abs() < 1e-6);
        assert!(decay_for(1.0_f64, 2.0, 1.0, 1.0).is_err());
    }

    /// The acceptance temperature cools with accepted proposals only.
    #[test]
    fn schedule_counts_acceptances() {
        let mut schedule = AsaSchedule::new(1.0_f64, 0.5, 1.0).unwrap();
        let rejected = Decision {
            step: 0,
            accepted: false,
            worsening: true,
        };

        schedule.observe(rejected);
        assert_eq!(schedule.temperature(5), 1.0);

        schedule.observe(Decision {
            accepted: true,
            ..rejected
        });
        assert!((schedule.temperature(0) - (-0.5_f64).exp()).abs() < 1e-12);
    }

    /// Insensitive parameters are heated, up to their initial temperature.
    #[test]
    fn reannealing_heats_flat_directions() {
        let bounds = [(0.0, 1.0); 2];
        let mut proposal = AsaProposal::new(&bounds, 1.0_f64, 1.0, 0.5).unwrap();
        proposal.times = [100.0, 100.0];
        let before = proposal.temperatures();

        proposal.reanneal(&[10.0, 1.0]);
        let after = proposal.temperatures();

        assert!((after[0] - before[0]).abs() < 1e-12);
        assert!(after[1] > before[1]);
        assert!(after[1] <= 1.0);
    }
}
