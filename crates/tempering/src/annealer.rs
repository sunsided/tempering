//! The resumable annealing state machine.

use core::borrow::BorrowMut;
use core::num::NonZeroU64;

use rand_core::Rng;
use tempering_core::{Budget, Error, Progress, StopReason, Work};

use crate::proposal::{LogProbabilityOf, TemperatureOf};
use crate::{
    Acceptance, BestTracker, Checkpoint, Constant, Decision, Descent, Energy, EnergyOnly,
    Evaluation, HastingsProposal, Metropolis, Observer, Proposed, Schedule, Snapshot, Stats,
    Threshold, TransactionalProblem, Unobserved,
};

/// The pending-proposal type of an annealer for problem `P`.
type ProposedFor<P> = Proposed<<P as TransactionalProblem>::Move, LogProbabilityOf<P>>;

/// The observable position of an annealing run.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnnealState<E> {
    /// Number of proposals processed so far; also the index of the next proposal.
    pub step: u64,
    /// Energy of the current state: the initial energy plus all accepted deltas.
    ///
    /// For floating-point energies that are not integer-valued this accumulates rounding
    /// error over long runs. Call [`Annealer::resync`] to replace it with a fresh evaluation,
    /// or let the annealer do so periodically with [`Annealer::with_resync_interval`].
    /// Integer energies do not drift.
    pub energy: E,
    /// Lowest [`energy`](Self::energy) seen so far, including the initial state.
    pub best_energy: E,
    /// Value of [`step`](Self::step) right after the best energy was reached; zero if the
    /// initial state is still the best.
    pub best_step: u64,
    /// Outcome counters.
    pub stats: Stats,
}

impl<E> AnnealState<E> {
    /// Returns the number of proposals decided since the best energy was last improved.
    ///
    /// A hill climber that has not improved for many times the size of its neighborhood has
    /// very likely reached a local minimum; an annealer in the same situation late in a run
    /// has frozen.
    #[must_use]
    pub const fn steps_since_best(&self) -> u64 {
        self.step.saturating_sub(self.best_step)
    }
}

/// What a single proposal did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport<E: Energy> {
    /// Index of the proposal, counted from zero.
    pub step: u64,
    /// Temperature the decision was made at.
    pub temperature: E::Temperature,
    /// Energy change the move would cause, whether or not it was accepted.
    pub delta: E,
    /// Whether the move was accepted and applied.
    pub accepted: bool,
    /// Whether the move produced a new best energy. Implies [`accepted`](Self::accepted).
    pub new_best: bool,
    /// Energy of the state after this step.
    pub energy: E,
    /// Work units the evaluation of this proposal reported, at least one.
    pub work_units: u64,
}

/// The opt-in periodic re-evaluation of the tracked energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PeriodicResync {
    /// A resync happens after every step whose count is a multiple of this.
    interval: NonZeroU64,
    /// Work units charged for one full energy evaluation.
    work_units: u64,
}

/// A simulated-annealing run that can be advanced in arbitrary slices.
///
/// The annealer owns the schedule, the counters and the best-state tracker. It does *not*
/// own the problem, the proposal or the random number generator; those are passed to every
/// call, so the caller keeps full control over the state between slices.
///
/// Each proposal goes through the same sequence:
///
/// 1. read the temperature for the current step from the schedule,
/// 2. draw a move from the proposal, which is told the temperature (random numbers:
///    whatever the proposal draws),
/// 3. [`begin`](TransactionalProblem::begin) a trial of the move, which reports the energy
///    change and the work it took. A [`ReversibleProblem`](crate::ReversibleProblem)
///    evaluates on the untouched state here; an apply-first problem makes the move,
/// 4. decide by the acceptance rule `A`; for the default [`Metropolis`] rule that is the
///    rule of the energy type (random numbers: at most one sample, see [`Energy::accept`]),
/// 5. [`commit`](TransactionalProblem::commit) the trial if the move was accepted and update
///    the best-state tracker on a new best, otherwise
///    [`rollback`](TransactionalProblem::rollback).
///
/// # Type parameters
///
/// - `P`: the problem, a [`TransactionalProblem`] and therefore also any
///   [`ReversibleProblem`](crate::ReversibleProblem). Never cloned.
/// - `S`: the cooling [`Schedule`].
/// - `B`: the [`BestTracker`]; [`EnergyOnly`] unless created with
///   [`with_checkpoint`](Self::with_checkpoint).
/// - `A`: the [`Acceptance`] rule; [`Metropolis`] unless replaced with
///   [`with_acceptance`](Self::with_acceptance).
///
/// # Other local-search methods
///
/// The acceptance rule is what distinguishes simulated annealing from its relatives, so the
/// same machine runs them: [`threshold_accepting`](Self::threshold_accepting) and
/// [`hill_climbing`](Self::hill_climbing) create an annealer with the matching rule, and
/// the aliases [`ThresholdAccepting`] and [`HillClimber`] name the resulting types.
///
/// # Checkpoints
///
/// With the `serde` feature the annealer implements `Serialize` and `Deserialize`: its
/// schedule, acceptance rule, best-state tracker, counters and any pending proposal. Save
/// it together with the problem state and the generator; restoring all three continues the
/// run bit-identically. Restored with a different problem state, call
/// [`resync`](Self::resync) first.
///
/// # External changes to the problem
///
/// The annealer assumes that nobody else changes the problem between calls. If the caller
/// does change it (a player moved a room, a sensor value arrived), call
/// [`resync`](Self::resync) before continuing.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(
        serialize = "S: serde::Serialize, A: serde::Serialize, B: serde::Serialize, P::Energy: serde::Serialize, P::Move: serde::Serialize, LogProbabilityOf<P>: serde::Serialize",
        deserialize = "S: serde::Deserialize<'de>, A: serde::Deserialize<'de>, B: serde::Deserialize<'de>, P::Energy: serde::Deserialize<'de>, P::Move: serde::Deserialize<'de>, LogProbabilityOf<P>: serde::Deserialize<'de>"
    ))
)]
pub struct Annealer<P: TransactionalProblem, S, B = EnergyOnly, A = Metropolis> {
    /// The cooling schedule.
    schedule: S,
    /// The rule that decides whether a proposed move is kept.
    acceptance: A,
    /// What to keep when a new best state is reached.
    best: B,
    /// Counters and energies.
    state: AnnealState<P::Energy>,
    /// A drawn proposal that did not fit into the last budget, kept for the next call.
    pending: Option<ProposedFor<P>>,
    /// Total number of steps after which the run is complete; `None` for no limit.
    step_limit: Option<u64>,
    /// The periodic resync, if the caller opted in.
    periodic_resync: Option<PeriodicResync>,
}

impl<P, S> Annealer<P, S, EnergyOnly>
where
    P: TransactionalProblem,
    S: Schedule<TemperatureOf<P>>,
{
    /// Creates an annealer that tracks the best energy but keeps no copy of the best state.
    ///
    /// Evaluates [`TransactionalProblem::energy`] once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn new(schedule: S, problem: &P) -> Result<Self, Error> {
        Self::with_tracker(schedule, problem, EnergyOnly)
    }
}

impl<P, S, T> Annealer<P, S, Checkpoint<T>>
where
    P: TransactionalProblem + Snapshot,
    S: Schedule<TemperatureOf<P>>,
    T: BorrowMut<P::Snapshot>,
{
    /// Creates an annealer that copies every new best state into `storage`.
    ///
    /// `storage` is caller-provided memory for one saved state: a [`Snapshot::Snapshot`] by
    /// value, or a mutable borrow of one, such as a `&'static mut` buffer. Its contents are
    /// overwritten with the initial state right away, so the snapshot is valid from the
    /// start.
    ///
    /// Evaluates [`TransactionalProblem::energy`] once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_checkpoint(schedule: S, problem: &P, storage: T) -> Result<Self, Error> {
        Self::with_tracker(schedule, problem, Checkpoint::new(storage))
    }
}

impl<P, S, T, A> Annealer<P, S, Checkpoint<T>, A>
where
    P: TransactionalProblem + Snapshot,
    T: BorrowMut<P::Snapshot>,
{
    /// Returns the saved best state.
    #[must_use]
    pub fn best_snapshot(&self) -> &P::Snapshot {
        self.best.snapshot().borrow()
    }

    /// Puts the problem back into the best state seen so far.
    ///
    /// The current energy becomes the best energy and a pending proposal, which was drawn for
    /// the state being replaced, is discarded. The step counter and the temperature are
    /// unaffected, so the run can continue from the best state.
    pub fn restore_best(&mut self, problem: &mut P) {
        problem.restore_from(self.best.snapshot().borrow());
        self.state.energy = self.state.best_energy;
        self.pending = None;
    }
}

impl<P, S> Annealer<P, S, EnergyOnly, Threshold>
where
    P: TransactionalProblem,
    S: Schedule<TemperatureOf<P>>,
{
    /// Creates a threshold-accepting run: a move is kept if it worsens the energy by no more
    /// than the current value of `schedule`.
    ///
    /// Shorthand for [`new`](Annealer::new) followed by
    /// [`with_acceptance(Threshold)`](Annealer::with_acceptance). The schedule is read as a
    /// threshold in energy units; every schedule of this crate can serve as one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn threshold_accepting(schedule: S, problem: &P) -> Result<Self, Error> {
        Ok(Annealer::new(schedule, problem)?.with_acceptance(Threshold))
    }
}

impl<P> Annealer<P, Constant<TemperatureOf<P>>, EnergyOnly, Descent>
where
    P: TransactionalProblem,
{
    /// Creates a hill climber: a move is kept if it does not worsen the energy.
    ///
    /// Shorthand for an annealer with a constant schedule of zero and the [`Descent`] rule.
    /// For the strict variant that refuses sideways moves, call
    /// [`with_acceptance(StrictDescent)`](Annealer::with_acceptance) on the result.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn hill_climbing(problem: &P) -> Result<Self, Error> {
        let frozen = Constant(P::Energy::FROZEN);

        Ok(Annealer::new(frozen, problem)?.with_acceptance(Descent))
    }
}

/// A threshold-accepting run, see [`Annealer::threshold_accepting`].
pub type ThresholdAccepting<P, S, B = EnergyOnly> = Annealer<P, S, B, Threshold>;

/// A hill-climbing run, see [`Annealer::hill_climbing`].
pub type HillClimber<P, B = EnergyOnly> = Annealer<P, Constant<TemperatureOf<P>>, B, Descent>;

impl<P, S, B> Annealer<P, S, B>
where
    P: TransactionalProblem,
    S: Schedule<TemperatureOf<P>>,
    B: BestTracker<P>,
{
    /// Creates an annealer with a custom best-state tracker.
    ///
    /// Evaluates [`TransactionalProblem::energy`] once and records the initial state with the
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
            acceptance: Metropolis,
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
            periodic_resync: None,
        })
    }
}

impl<P, S, B, A> Annealer<P, S, B, A>
where
    P: TransactionalProblem,
    S: Schedule<TemperatureOf<P>>,
    B: BestTracker<P>,
    A: Acceptance<P::Energy>,
{
    /// Replaces the acceptance rule and keeps everything else, including progress so far.
    ///
    /// This is how a run switches method: [`Threshold`] for threshold accepting, [`Descent`]
    /// or [`StrictDescent`](crate::StrictDescent) for hill climbing, or a rule of the
    /// caller's own. Switching mid-run is allowed, for example to finish an annealing run
    /// with a strict descent. A pending proposal is kept and decided by the new rule.
    #[must_use]
    pub fn with_acceptance<A2: Acceptance<P::Energy>>(
        self,
        acceptance: A2,
    ) -> Annealer<P, S, B, A2> {
        Annealer {
            schedule: self.schedule,
            acceptance,
            best: self.best,
            state: self.state,
            pending: self.pending,
            step_limit: self.step_limit,
            periodic_resync: self.periodic_resync,
        }
    }

    /// Returns the acceptance rule.
    #[must_use]
    pub const fn acceptance(&self) -> &A {
        &self.acceptance
    }

    /// Returns the schedule, for example to read the state of an adaptive one.
    #[must_use]
    pub const fn schedule(&self) -> &S {
        &self.schedule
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

    /// Re-evaluates the tracked energy after every `interval` proposals.
    ///
    /// This is opt-in and meant for floating-point energies that are not integer-valued,
    /// where the tracked energy is a long sum of rounded deltas. After every step whose count
    /// is a multiple of `interval`, the annealer does what [`resync`](Self::resync) does:
    /// it replaces the tracked energy by a fresh [`TransactionalProblem::energy`]. Without
    /// this call the annealer never re-evaluates on its own and resyncing stays the caller's
    /// job.
    ///
    /// The full evaluation is real work, so it is charged to the step that triggers it: one
    /// additional evaluation and `work_units` additional work units. Because the trigger
    /// depends on the step count only, the run still does not depend on how it is sliced
    /// into budgets.
    #[must_use]
    pub const fn with_resync_interval(mut self, interval: NonZeroU64, work_units: u64) -> Self {
        self.periodic_resync = Some(PeriodicResync {
            interval,
            work_units,
        });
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
    pub fn temperature(&self) -> TemperatureOf<P> {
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
    /// Replaces the tracked current energy by a fresh [`TransactionalProblem::energy`],
    /// discards a pending proposal (it was drawn for the old state), and records the state as
    /// the new best if its energy is below the best so far. Also useful to shed accumulated
    /// rounding error on long runs; [`with_resync_interval`](Self::with_resync_interval)
    /// automates that.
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
    /// Reports what the acceptance rule reports, see [`Acceptance::accept`]. In
    /// each of these cases the problem is left as it was, an open trial is rolled back, and
    /// the step counter does not advance:
    ///
    /// - [`Error::InvalidTemperature`] for a bad schedule value. This is detected before a
    ///   proposal is drawn: no random numbers are consumed and a pending proposal is kept.
    /// - [`Error::NonFiniteEnergy`] for a NaN delta and [`Error::InvalidProbability`] for bad
    ///   proposal log-probabilities. The offending proposal is dropped, so the random numbers
    ///   it consumed are gone and the run is no longer on the path it would have taken.
    ///
    /// With [`with_resync_interval`](Self::with_resync_interval), a step that triggers a
    /// resync can also fail with [`Error::NonFiniteEnergy`] from the full evaluation. The
    /// step itself is then already decided and counted.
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
        let proposed = self.take_or_propose(problem, proposal, temperature, rng);
        let (trial, evaluation) = problem.begin(&proposed.mv);

        let report = self.conclude(proposed, trial, evaluation, temperature, problem, rng)?;

        self.resynced(report, problem)
    }

    /// Processes proposals until the budget or the step limit stops the run.
    ///
    /// Every proposal costs one step, one evaluation and the work units its
    /// [`Evaluation`] reports (at least one). The cost is charged to `budget`, which is
    /// decremented in place and never overdrawn: a proposal that does not fit is **not**
    /// decided. It is kept and becomes the first proposal of the next call, so the run takes
    /// the same path no matter how it is sliced.
    ///
    /// Consequently:
    ///
    /// - `Budget::Steps(n)` processes exactly `n` proposals (fewer only if the step limit is
    ///   reached) and ends at zero. So does `Budget::Evaluations(n)` unless a periodic
    ///   resync adds evaluations.
    /// - `Budget::WorkUnits(n)` may end with a remainder smaller than the cost of the kept
    ///   proposal. A budget that can never cover that cost makes no progress; the returned
    ///   [`Progress::spent`] is then zero.
    ///
    /// # What a kept proposal costs
    ///
    /// The work of a proposal is known only once its trial has begun. Under a work-unit
    /// budget the last proposal of a call is therefore begun, found too expensive, rolled
    /// back, and begun again by the next call. That is one extra evaluation per call, and
    /// for an apply-first problem one extra apply and undo; it is not charged. Step and
    /// evaluation budgets know their price up front and never begin a trial in vain.
    ///
    /// # Errors
    ///
    /// Same as [`step`](Self::step). Proposals processed before the failing one stay applied
    /// and charged; a proposal that failed to be decided is neither. No [`Progress`] is
    /// returned in that case: read what was done from `budget` and [`state`](Self::state).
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
        self.advance_with(problem, proposal, rng, budget, &mut Unobserved)
    }

    /// Like [`advance`](Self::advance), and hands the report of every decided proposal to
    /// `observer`.
    ///
    /// The observer receives the same [`StepReport`] that [`step`](Self::step) would return,
    /// once per proposal and in order. Pass a closure, a [`Recorder`](crate::Recorder) over
    /// a caller-provided slice, or any other [`Observer`]. Observing does not change the
    /// run: the path, the budget accounting and the random numbers consumed are those of
    /// `advance`.
    ///
    /// # Errors
    ///
    /// Same as [`advance`](Self::advance). The observer is not called for a proposal that
    /// failed to be decided, nor for one whose periodic resync failed.
    pub fn advance_with<Q, R, O>(
        &mut self,
        problem: &mut P,
        proposal: &mut Q,
        rng: &mut R,
        budget: &mut Budget,
        observer: &mut O,
    ) -> Result<Progress, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
        O: Observer<P::Energy> + ?Sized,
    {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            if !budget.can_afford(self.cost_of_next(1)) {
                break StopReason::BudgetExhausted;
            }

            let temperature = self.checked_temperature()?;
            let proposed = self.take_or_propose(problem, proposal, temperature, rng);
            let (trial, evaluation) = problem.begin(&proposed.mv);
            let cost = self.cost_of_next(evaluation.work_units);

            if !budget.can_afford(cost) {
                problem.rollback(trial);
                self.pending = Some(proposed);
                break StopReason::BudgetExhausted;
            }

            let report = self.conclude(proposed, trial, evaluation, temperature, problem, rng)?;
            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
            observer.observe(&self.resynced(report, problem)?);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Returns what the next proposal is charged if its evaluation reports `work_units`.
    ///
    /// A proposal costs one step, one evaluation and at least one work unit. If deciding it
    /// triggers a periodic resync, the full evaluation is added. Called with a work of one,
    /// this is the least the next proposal can cost.
    ///
    /// Whether a resync follows is read off the current step count, so both calls made for
    /// one proposal agree as long as deciding a proposal advances the count by exactly one.
    fn cost_of_next(&self, work_units: u64) -> Work {
        let proposal = Work::new(1, 1, work_units.max(1));

        match self.periodic_resync {
            Some(resync) if self.resync_follows_next(resync) => {
                proposal.saturating_add(Work::new(0, 1, resync.work_units))
            }
            _ => proposal,
        }
    }

    /// Returns `true` if deciding the next proposal completes an interval of `resync`.
    const fn resync_follows_next(&self, resync: PeriodicResync) -> bool {
        self.state.step.wrapping_add(1) % resync.interval.get() == 0
    }

    /// Runs the periodic resync if it is due and returns `report` with the energy after it.
    fn resynced(
        &mut self,
        mut report: StepReport<P::Energy>,
        problem: &P,
    ) -> Result<StepReport<P::Energy>, Error> {
        self.resync_if_due(problem)?;
        report.energy = self.state.energy;

        Ok(report)
    }

    /// Re-evaluates the tracked energy if the step just counted completed an interval.
    fn resync_if_due(&mut self, problem: &P) -> Result<(), Error> {
        let due = self
            .periodic_resync
            .is_some_and(|resync| self.state.step % resync.interval == 0);

        if due {
            self.resync(problem)?;
        }

        Ok(())
    }

    /// Returns the kept proposal, or draws a new one for `temperature`.
    ///
    /// A kept proposal was drawn for the same step and therefore at the same temperature.
    fn take_or_propose<Q, R>(
        &mut self,
        problem: &P,
        proposal: &mut Q,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> ProposedFor<P>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        match self.pending.take() {
            Some(pending) => pending,
            None => proposal.propose_at(problem, temperature, rng),
        }
    }

    /// Reads the temperature of the next proposal and refuses values the rule cannot use.
    ///
    /// Checking before a proposal is drawn means a bad schedule value consumes no random
    /// numbers and leaves a pending proposal in place.
    fn checked_temperature(&self) -> Result<TemperatureOf<P>, Error> {
        let temperature = self.temperature();
        P::Energy::check_temperature(temperature)?;

        Ok(temperature)
    }

    /// Decides the open trial of `proposed` at `temperature` and commits or rolls it back.
    ///
    /// On an error from the acceptance rule the trial is rolled back and nothing is counted.
    fn conclude<R: Rng + ?Sized>(
        &mut self,
        proposed: ProposedFor<P>,
        trial: P::Trial,
        evaluation: Evaluation<P::Energy>,
        temperature: TemperatureOf<P>,
        problem: &mut P,
        rng: &mut R,
    ) -> Result<StepReport<P::Energy>, Error> {
        let Proposed {
            mv,
            log_q_forward,
            log_q_reverse,
        } = proposed;
        let delta = evaluation.delta;
        let step = self.state.step;

        let decided = self
            .acceptance
            .accept(delta, temperature, log_q_forward, log_q_reverse, rng);
        let accepted = match decided {
            Ok(accepted) => accepted,
            Err(error) => {
                problem.rollback(trial);
                return Err(error);
            }
        };

        self.state.step += 1;
        self.schedule.observe(Decision {
            step,
            accepted,
            worsening: delta > P::Energy::ZERO,
        });

        let new_best = if accepted {
            problem.commit(&mv, trial, delta);
            self.count_accepted(problem, delta)
        } else {
            problem.rollback(trial);
            self.state.stats.rejected += 1;
            false
        };

        Ok(StepReport {
            step,
            temperature,
            delta,
            accepted,
            new_best,
            energy: self.state.energy,
            work_units: evaluation.work_units.max(1),
        })
    }

    /// Updates energy, counters and the best state after a move was committed.
    ///
    /// Returns `true` if the move produced a new best energy.
    fn count_accepted(&mut self, problem: &P, delta: P::Energy) -> bool {
        self.state.energy = self.state.energy.add_delta(delta);
        self.state.stats.accepted += 1;

        if delta > P::Energy::ZERO {
            self.state.stats.uphill += 1;
        }

        let new_best = self.note_if_best(problem);

        if new_best {
            self.state.stats.new_bests += 1;
        }

        new_best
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
fn checked_energy<P: TransactionalProblem + ?Sized>(problem: &P) -> Result<P::Energy, Error> {
    let energy = problem.energy();

    if energy.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    Ok(energy)
}
