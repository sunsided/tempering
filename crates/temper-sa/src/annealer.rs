//! The resumable annealing state machine.

use rand_core::Rng;
use temper_core::{Budget, Cost, Error, Progress, StopReason};

use crate::{
    BestTracker, Checkpoint, EnergyOnly, HastingsProposal, Proposed, Real, ReversibleProblem,
    Schedule, Snapshot, Stats, decide, log_acceptance,
};

/// The observable position of an annealing run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnealState<E> {
    /// Number of proposals processed so far; also the index of the next proposal.
    pub step: u64,
    /// Energy of the current state: the initial energy plus all accepted deltas.
    ///
    /// For non-integer energies this accumulates rounding error over long runs. Call
    /// [`Annealer::resync`] to replace it with a fresh evaluation.
    pub energy: E,
    /// Lowest [`energy`](Self::energy) seen so far, including the initial state.
    pub best_energy: E,
    /// Value of [`step`](Self::step) right after the best energy was reached; zero if the
    /// initial state is still the best.
    pub best_step: u64,
    /// Outcome counters.
    pub stats: Stats,
}

/// What a single proposal did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport<E> {
    /// Index of the proposal, counted from zero.
    pub step: u64,
    /// Temperature the decision was made at.
    pub temperature: E,
    /// Energy change the move would cause, whether or not it was accepted.
    pub delta: E,
    /// Whether the move was accepted and applied.
    pub accepted: bool,
    /// Energy of the state after this step.
    pub energy: E,
}

/// A proposal that has been drawn but not yet decided.
struct Pending<M, E> {
    /// The move and its proposal log-probabilities.
    proposed: Proposed<M, E>,
    /// What deciding this proposal will be charged.
    cost: Cost,
}

/// A simulated-annealing run that can be advanced in arbitrary slices.
///
/// The annealer owns the schedule, the counters and the best-state tracker. It does *not*
/// own the problem, the proposal or the random number generator; those are passed to every
/// call, so the caller keeps full control over the state between slices.
///
/// Each proposal goes through the same sequence:
///
/// 1. draw a move from the proposal (random numbers: whatever the proposal draws),
/// 2. read the temperature for the current step from the schedule,
/// 3. ask the problem for the energy change, without touching the state,
/// 4. decide by the Metropolis-Hastings rule (random numbers: at most one sample, see
///    [`decide`]),
/// 5. apply the move if it was accepted, and update the best-state tracker on a new best.
///
/// # Type parameters
///
/// - `P`: the problem. Never cloned.
/// - `S`: the cooling [`Schedule`].
/// - `B`: the [`BestTracker`]; [`EnergyOnly`] unless created with
///   [`with_checkpoint`](Self::with_checkpoint).
///
/// # External changes to the problem
///
/// The annealer assumes that nobody else changes the problem between calls. If the caller
/// does change it (a player moved a room, a sensor value arrived), call
/// [`resync`](Self::resync) before continuing.
pub struct Annealer<P: ReversibleProblem, S, B = EnergyOnly> {
    /// The cooling schedule.
    schedule: S,
    /// What to keep when a new best state is reached.
    best: B,
    /// Counters and energies.
    state: AnnealState<P::Energy>,
    /// A drawn proposal that did not fit into the last budget, kept for the next call.
    pending: Option<Pending<P::Move, P::Energy>>,
    /// Total number of steps after which the run is complete; `None` for no limit.
    step_limit: Option<u64>,
}

impl<P, S> Annealer<P, S, EnergyOnly>
where
    P: ReversibleProblem,
    S: Schedule<P::Energy>,
{
    /// Creates an annealer that tracks the best energy but keeps no copy of the best state.
    ///
    /// Evaluates [`ReversibleProblem::energy`] once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn new(schedule: S, problem: &P) -> Result<Self, Error> {
        Self::with_tracker(schedule, problem, EnergyOnly)
    }
}

impl<P, S> Annealer<P, S, Checkpoint<P::Snapshot>>
where
    P: ReversibleProblem + Snapshot,
    S: Schedule<P::Energy>,
{
    /// Creates an annealer that copies every new best state into `storage`.
    ///
    /// `storage` is caller-provided memory for one saved state. Its contents are overwritten
    /// with the initial state right away, so the snapshot is valid from the start.
    ///
    /// Evaluates [`ReversibleProblem::energy`] once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_checkpoint(schedule: S, problem: &P, storage: P::Snapshot) -> Result<Self, Error> {
        Self::with_tracker(schedule, problem, Checkpoint::new(storage))
    }

    /// Returns the saved best state.
    #[must_use]
    pub const fn best_snapshot(&self) -> &P::Snapshot {
        self.best.snapshot()
    }

    /// Puts the problem back into the best state seen so far.
    ///
    /// The current energy becomes the best energy and a pending proposal, which was drawn for
    /// the state being replaced, is discarded. The step counter and the temperature are
    /// unaffected, so the run can continue from the best state.
    pub fn restore_best(&mut self, problem: &mut P) {
        problem.restore_from(self.best.snapshot());
        self.state.energy = self.state.best_energy;
        self.pending = None;
    }
}

impl<P, S, B> Annealer<P, S, B>
where
    P: ReversibleProblem,
    S: Schedule<P::Energy>,
    B: BestTracker<P>,
{
    /// Creates an annealer with a custom best-state tracker.
    ///
    /// Evaluates [`ReversibleProblem::energy`] once and records the initial state with the
    /// tracker.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_tracker(schedule: S, problem: &P, mut best: B) -> Result<Self, Error> {
        let energy = checked_energy(problem)?;
        best.record(problem);

        Ok(Self {
            schedule,
            best,
            state: AnnealState {
                step: 0,
                energy,
                best_energy: energy,
                best_step: 0,
                stats: Stats::default(),
            },
            pending: None,
            step_limit: None,
        })
    }

    /// Ends the run after `limit` proposals in total.
    ///
    /// [`advance`](Self::advance) then reports [`StopReason::Completed`] instead of working
    /// past the limit. [`step`](Self::step) is not affected.
    #[must_use]
    pub fn with_step_limit(mut self, limit: u64) -> Self {
        self.step_limit = Some(limit);
        self
    }

    /// Returns the counters and energies of the run.
    #[must_use]
    pub const fn state(&self) -> &AnnealState<P::Energy> {
        &self.state
    }

    /// Returns the best-state tracker.
    #[must_use]
    pub const fn best(&self) -> &B {
        &self.best
    }

    /// Returns the temperature the next proposal will be decided at.
    #[must_use]
    pub fn temperature(&self) -> P::Energy {
        self.schedule.temperature(self.state.step)
    }

    /// Returns `true` once the step limit, if any, has been reached.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.step_limit
            .is_some_and(|limit| self.state.step >= limit)
    }

    /// Returns `true` if a drawn proposal is waiting for a budget it fits into.
    #[must_use]
    pub const fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Re-reads the energy after the problem was changed from outside.
    ///
    /// Replaces the tracked current energy by a fresh [`ReversibleProblem::energy`], discards
    /// a pending proposal (it was drawn for the old state), and records the state as the new
    /// best if its energy is below the best so far. Also useful to shed accumulated rounding
    /// error on long runs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the energy is NaN. The annealer is unchanged in
    /// that case.
    pub fn resync(&mut self, problem: &P) -> Result<(), Error> {
        self.state.energy = checked_energy(problem)?;
        self.pending = None;
        self.note_if_best(problem);

        Ok(())
    }

    /// Processes exactly one proposal.
    ///
    /// Uses the pending proposal if a previous [`advance`](Self::advance) left one, otherwise
    /// draws a new one. No budget and no step limit applies.
    ///
    /// # Errors
    ///
    /// Reports what [`log_acceptance`] reports. In every case the problem is not modified and
    /// the step counter does not advance.
    ///
    /// - [`Error::InvalidTemperature`] for a bad schedule value. This is detected before a
    ///   proposal is drawn: no random numbers are consumed and a pending proposal is kept.
    /// - [`Error::NonFiniteEnergy`] for a NaN delta and [`Error::InvalidProbability`] for bad
    ///   proposal log-probabilities. The offending proposal is dropped, so the random numbers
    ///   it consumed are gone and the run is no longer on the path it would have taken.
    pub fn step<Q, R>(
        &mut self,
        problem: &mut P,
        proposal: &mut Q,
        rng: &mut R,
    ) -> Result<StepReport<P::Energy>, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        let temperature = self.checked_temperature()?;
        let pending = self.take_or_propose(problem, proposal, rng);

        self.decide_pending(pending, temperature, problem, rng)
    }

    /// Processes proposals until the budget or the step limit stops the run.
    ///
    /// Every proposal costs one step, one evaluation and
    /// [`ReversibleProblem::work_units`] work units (at least one). The cost is charged to
    /// `budget`, which is decremented in place and never overdrawn: a proposal that does not
    /// fit is **not** processed. It is kept and becomes the first proposal of the next call,
    /// so the run takes the same path no matter how it is sliced.
    ///
    /// Consequently:
    ///
    /// - `Budget::Steps(n)` and `Budget::Evaluations(n)` process exactly `n` proposals
    ///   (fewer only if the step limit is reached) and end at zero.
    /// - `Budget::WorkUnits(n)` may end with a remainder smaller than the cost of the kept
    ///   proposal. A budget that can never cover that cost makes no progress; the returned
    ///   [`Progress::spent`] is then zero.
    ///
    /// # Errors
    ///
    /// Same as [`step`](Self::step). Proposals processed before the failing one stay applied
    /// and charged; the failing one is neither. No [`Progress`] is returned in that case: read
    /// what was done from `budget` and [`state`](Self::state).
    pub fn advance<Q, R>(
        &mut self,
        problem: &mut P,
        proposal: &mut Q,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        let mut spent = Cost::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            if budget.is_exhausted() {
                break StopReason::BudgetExhausted;
            }

            let temperature = self.checked_temperature()?;
            let pending = self.take_or_propose(problem, proposal, rng);
            let cost = pending.cost;

            if !budget.can_afford(cost) {
                self.pending = Some(pending);
                break StopReason::BudgetExhausted;
            }

            self.decide_pending(pending, temperature, problem, rng)?;
            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Returns the kept proposal, or draws a new one and prices it.
    fn take_or_propose<Q, R>(
        &mut self,
        problem: &P,
        proposal: &mut Q,
        rng: &mut R,
    ) -> Pending<P::Move, P::Energy>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        if let Some(pending) = self.pending.take() {
            return pending;
        }

        let proposed = proposal.propose(problem, rng);
        let work_units = problem.work_units(&proposed.mv).max(1);

        Pending {
            proposed,
            cost: Cost::new(1, 1, work_units),
        }
    }

    /// Reads the temperature of the next proposal and refuses values the rule cannot use.
    ///
    /// Checking before a proposal is drawn means a bad schedule value consumes no random
    /// numbers and leaves a pending proposal in place.
    fn checked_temperature(&self) -> Result<P::Energy, Error> {
        let temperature = self.temperature();

        if !temperature.is_finite() || temperature < P::Energy::ZERO {
            return Err(Error::InvalidTemperature);
        }

        Ok(temperature)
    }

    /// Evaluates, decides and, if accepted, applies one drawn proposal at `temperature`.
    fn decide_pending<R: Rng + ?Sized>(
        &mut self,
        pending: Pending<P::Move, P::Energy>,
        temperature: P::Energy,
        problem: &mut P,
        rng: &mut R,
    ) -> Result<StepReport<P::Energy>, Error> {
        let Proposed {
            mv,
            log_q_forward,
            log_q_reverse,
        } = pending.proposed;

        let step = self.state.step;
        let delta = problem.delta_energy(&mv);
        let log_alpha = log_acceptance(delta, temperature, log_q_forward, log_q_reverse)?;
        let accepted = decide(log_alpha, rng);

        self.state.step += 1;

        if accepted {
            self.commit(problem, &mv, delta);
        } else {
            self.state.stats.rejected += 1;
        }

        Ok(StepReport {
            step,
            temperature,
            delta,
            accepted,
            energy: self.state.energy,
        })
    }

    /// Applies an accepted move and updates energy, counters and the best state.
    fn commit(&mut self, problem: &mut P, mv: &P::Move, delta: P::Energy) {
        // The undo token is not needed: the decision was made before touching the state.
        let _undo = problem.apply(mv);

        self.state.energy = self.state.energy + delta;
        self.state.stats.accepted += 1;

        if delta > P::Energy::ZERO {
            self.state.stats.uphill += 1;
        }

        if self.note_if_best(problem) {
            self.state.stats.new_bests += 1;
        }
    }

    /// Records the current state as the best if its energy is strictly below the best so far.
    ///
    /// Returns `true` if a new best was recorded.
    fn note_if_best(&mut self, problem: &P) -> bool {
        if self.state.energy >= self.state.best_energy {
            return false;
        }

        self.state.best_energy = self.state.energy;
        self.state.best_step = self.state.step;
        self.best.record(problem);

        true
    }
}

/// Reads the total energy of `problem` and refuses NaN.
fn checked_energy<P: ReversibleProblem + ?Sized>(problem: &P) -> Result<P::Energy, Error> {
    let energy = problem.energy();

    if energy.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    Ok(energy)
}
