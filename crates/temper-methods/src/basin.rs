//! Basin hopping: a Metropolis walk over local minima.
//!
//! Wales and Doye's method alternates three phases. A **kick** applies a few random moves
//! unconditionally to leave the current basin. A **descent** then accepts only moves that
//! do not worsen the energy until it has seen `patience` proposals in a row without a
//! strict improvement, which places the state at (or near) a local minimum. Finally the
//! new minimum is **judged** against the previous one by the Metropolis rule at a fixed
//! temperature: accepted, it becomes the new reference; rejected, the state is restored
//! from a caller-provided snapshot of the previous minimum.
//!
//! ```mermaid
//! stateDiagram-v2
//!     [*] --> Descend: initial minimization
//!     Descend --> Judge: patience exhausted
//!     Judge --> Kick: keep or restore
//!     Kick --> Descend: kicks applied
//! ```
//!
//! Every proposal of a kick or a descent costs one step, one evaluation and its work
//! units; judging costs nothing. A run is independent of how it is sliced into budgets.

use core::borrow::BorrowMut;

use rand_core::Rng;
use temper_core::{Budget, Error, Progress, StopReason, Work};
use temper_san::{
    BestTracker, Energy, EnergyOnly, LogProbability, Proposal, Snapshot, TemperatureOf,
    TransactionalProblem,
};

use crate::meter::{self, Begun, CHEAPEST};

/// The parameters of a basin-hopping run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings<T> {
    /// Temperature of the Metropolis test between consecutive minima.
    pub temperature: T,
    /// Moves applied unconditionally to leave a basin. Zero turns the method into
    /// repeated descents from the same minimum, which only makes sense with a stochastic
    /// local proposal.
    pub kicks: u32,
    /// Proposals in a row without a strict improvement after which a descent stops.
    /// Positive.
    pub patience: u32,
    /// Proposals after which a descent stops in any case. Positive.
    pub max_descent: u32,
}

/// The observable position of a basin-hopping run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopState<E> {
    /// Proposals processed so far, kicks and descents together.
    pub steps: u64,
    /// Minima judged so far, not counting the initial one.
    pub hops: u64,
    /// Minima accepted by the Metropolis test.
    pub accepted_hops: u64,
    /// Energy of the current state.
    pub energy: E,
    /// Energy of the minimum the run would return to on a rejection.
    pub minimum_energy: E,
    /// Lowest energy seen so far, in any phase.
    pub best_energy: E,
}

/// What the run is doing at the moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Descending; counts proposals made and proposals since the last strict improvement.
    Descend {
        /// Proposals of this descent so far.
        steps: u32,
        /// Proposals since the last strict improvement.
        stale: u32,
    },
    /// Kicking; counts the kick moves still to apply.
    Kick {
        /// Kick moves still to apply.
        left: u32,
    },
}

/// A resumable basin-hopping run over a problem that can save and restore its state.
///
/// The run owns its counters, the snapshot storage `T` of the current minimum and a
/// best-state tracker `B`, which is [`EnergyOnly`] by default and can be a
/// [`Checkpoint`](temper_san::Checkpoint) to keep the best state as well. The problem, the
/// two proposals and the random number generator are passed to every call.
pub struct BasinHopping<P: TransactionalProblem + Snapshot, T, B = EnergyOnly> {
    /// The parameters.
    settings: Settings<TemperatureOf<P>>,
    /// Storage holding the current minimum, restored on a rejected hop.
    minimum: T,
    /// What to keep when a new best state is reached.
    best: B,
    /// Counters and energies.
    state: HopState<P::Energy>,
    /// The phase the next proposal belongs to.
    phase: Phase,
    /// Whether the descent under way is the initial one, which is not judged.
    initial_descent: bool,
    /// A drawn proposal that did not fit into the last budget, kept for the next call.
    pending: Option<P::Move>,
    /// Number of hops after which the run is complete; `None` for no limit.
    hop_limit: Option<u64>,
}

impl<P, T> BasinHopping<P, T, EnergyOnly>
where
    P: TransactionalProblem + Snapshot,
    T: BorrowMut<P::Snapshot>,
{
    /// Creates a run that tracks the best energy only.
    ///
    /// `storage` is caller-provided memory for one saved state. Evaluates the energy once.
    ///
    /// # Errors
    ///
    /// See [`with_tracker`](Self::with_tracker).
    pub fn new(
        settings: Settings<TemperatureOf<P>>,
        problem: &P,
        storage: T,
    ) -> Result<Self, Error> {
        Self::with_tracker(settings, problem, storage, EnergyOnly)
    }
}

impl<P, T, B> BasinHopping<P, T, B>
where
    P: TransactionalProblem + Snapshot,
    T: BorrowMut<P::Snapshot>,
    B: BestTracker<P>,
{
    /// Creates a run with a custom best-state tracker.
    ///
    /// Evaluates the energy once, saves the initial state into `storage` and records it
    /// with the tracker. The run starts with a descent from the initial state.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if `patience` or `max_descent` is zero.
    /// - [`Error::InvalidTemperature`] if the temperature is NaN, negative or infinite.
    /// - [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_tracker(
        settings: Settings<TemperatureOf<P>>,
        problem: &P,
        mut storage: T,
        mut best: B,
    ) -> Result<Self, Error> {
        if settings.patience == 0 || settings.max_descent == 0 {
            return Err(Error::InvalidParameter);
        }

        P::Energy::check_temperature(settings.temperature)?;
        let energy = meter::checked_energy(problem)?;
        problem.snapshot_into(storage.borrow_mut());
        best.record(problem);

        Ok(Self {
            settings,
            minimum: storage,
            best,
            state: HopState {
                steps: 0,
                hops: 0,
                accepted_hops: 0,
                energy,
                minimum_energy: energy,
                best_energy: energy,
            },
            phase: Phase::Descend { steps: 0, stale: 0 },
            initial_descent: true,
            pending: None,
            hop_limit: None,
        })
    }

    /// Ends the run after `limit` judged minima.
    #[must_use]
    pub const fn with_hop_limit(mut self, limit: u64) -> Self {
        self.hop_limit = Some(limit);
        self
    }

    /// Returns the counters and energies.
    #[must_use]
    pub const fn state(&self) -> &HopState<P::Energy> {
        &self.state
    }

    /// Returns the best-state tracker.
    #[must_use]
    pub const fn best(&self) -> &B {
        &self.best
    }

    /// Returns the storage holding the current minimum.
    #[must_use]
    pub const fn minimum(&self) -> &T {
        &self.minimum
    }

    /// Returns `true` once the hop limit, if any, has been reached.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.hop_limit.is_some_and(|limit| self.state.hops >= limit)
    }

    /// Processes proposals until the budget or the hop limit stops the run.
    ///
    /// `kick` draws the moves that leave a basin, `local` the moves of a descent. Both are
    /// plain [`Proposal`]s: neither phase samples a distribution, so no Hastings
    /// correction applies. The budget rule is that of
    /// [`Annealer::advance`](temper_san::Annealer::advance).
    ///
    /// # Errors
    ///
    /// - [`Error::NonFiniteEnergy`] if a move's energy change is NaN; its trial is rolled
    ///   back and it is not counted.
    /// - Whatever the Metropolis test of the energy type reports when judging a minimum.
    pub fn advance<K, L, R>(
        &mut self,
        problem: &mut P,
        kick: &mut K,
        local: &mut L,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        K: Proposal<P>,
        L: Proposal<P>,
        R: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            if self.advance_phase(problem, rng)? {
                continue;
            }

            if !budget.can_afford(CHEAPEST) {
                break StopReason::BudgetExhausted;
            }

            let mv = match (self.pending.take(), self.phase) {
                (Some(mv), _) => mv,
                (None, Phase::Kick { .. }) => kick.propose(problem, rng),
                (None, Phase::Descend { .. }) => local.propose(problem, rng),
            };

            let Some(begun) = meter::begin(problem, &mv, budget)? else {
                self.pending = Some(mv);
                break StopReason::BudgetExhausted;
            };

            budget.charge(begun.cost)?;
            spent = spent.saturating_add(begun.cost);
            self.decide(problem, &mv, begun);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Moves to the next phase if the current one is finished.
    ///
    /// Returns `true` if the phase changed, which costs no budget.
    fn advance_phase<R: Rng + ?Sized>(
        &mut self,
        problem: &mut P,
        rng: &mut R,
    ) -> Result<bool, Error> {
        match self.phase {
            Phase::Kick { left: 0 } => {
                self.phase = Phase::Descend { steps: 0, stale: 0 };
                Ok(true)
            }
            Phase::Descend { steps, stale }
                if stale >= self.settings.patience || steps >= self.settings.max_descent =>
            {
                self.judge(problem, rng)?;
                self.phase = Phase::Kick {
                    left: self.settings.kicks,
                };
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Decides the open trial of `mv` by the rule of the current phase.
    fn decide(&mut self, problem: &mut P, mv: &P::Move, begun: Begun<P>) {
        let delta = begun.evaluation.delta;
        self.state.steps += 1;

        match &mut self.phase {
            Phase::Kick { left } => {
                *left -= 1;
                problem.commit(mv, begun.trial, delta);
                self.moved(problem, delta);
            }
            Phase::Descend { steps, stale } => {
                *steps += 1;
                *stale = if delta < P::Energy::ZERO {
                    0
                } else {
                    *stale + 1
                };

                if delta <= P::Energy::ZERO {
                    problem.commit(mv, begun.trial, delta);
                    self.moved(problem, delta);
                } else {
                    problem.rollback(begun.trial);
                }
            }
        }
    }

    /// Updates the energy after a committed move and records a new best.
    fn moved(&mut self, problem: &P, delta: P::Energy) {
        self.state.energy = self.state.energy.add_delta(delta);

        if self.state.energy < self.state.best_energy {
            self.state.best_energy = self.state.energy;
            self.best.record(problem);
        }
    }

    /// Judges the minimum a descent ended in against the previous one.
    ///
    /// The initial descent is not judged: its minimum becomes the first reference.
    fn judge<R: Rng + ?Sized>(&mut self, problem: &mut P, rng: &mut R) -> Result<(), Error> {
        if core::mem::take(&mut self.initial_descent) {
            self.keep(problem);
            return Ok(());
        }

        let delta = self.state.energy - self.state.minimum_energy;
        let symmetric = <P::Energy as Energy>::LogProbability::SYMMETRIC;
        let accepted =
            P::Energy::accept(delta, self.settings.temperature, symmetric, symmetric, rng)?;
        self.state.hops += 1;

        if accepted {
            self.state.accepted_hops += 1;
            self.keep(problem);
        } else {
            problem.restore_from(self.minimum.borrow());
            self.state.energy = self.state.minimum_energy;
        }

        Ok(())
    }

    /// Makes the current state the reference minimum.
    fn keep(&mut self, problem: &P) {
        self.state.minimum_energy = self.state.energy;
        problem.snapshot_into(self.minimum.borrow_mut());
    }
}
