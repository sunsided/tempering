//! Tabu search over a sampled candidate list, with a fixed-size tabu memory.
//!
//! Each iteration draws `candidates` moves from a proposal, scores each one without
//! keeping it, and then makes the best *admissible* one, even if it worsens the energy.
//! A move is admissible unless its [key](TabuKey) is among the keys of the last `N` moves
//! made, with one exception, the aspiration criterion: a move that would reach a new best
//! energy is always admissible. Remembering what was just done, instead of refusing
//! worsening moves, is what lets tabu search walk out of a local minimum without cycling
//! straight back into it.
//!
//! The memory is an array of `N` keys, so the tenure is a compile-time constant and the
//! search allocates nothing. Every scored candidate costs one step, one evaluation and its
//! work units; making the chosen move costs one more evaluation, because the trial is
//! begun again. Runs are independent of how they are sliced into budgets.

use crate::{BestTracker, Energy, EnergyOnly, Proposal, TransactionalProblem};
use rand_core::Rng;
use tempering_core::{Budget, Error, Progress, StopReason, Work};

use crate::methods::meter::{self, CHEAPEST};

/// What identifies a move, and its inverse, in the tabu memory.
///
/// A good key is shared by a move and the move that undoes it, so that the memory forbids
/// walking straight back: the unordered pair of positions of a swap, the item a
/// relocation moved, the variable an assignment changed. Every closure `FnMut(&M) -> K`
/// is a key function.
pub trait TabuKey<M> {
    /// The key type.
    type Key: Copy + PartialEq;

    /// Returns the key of `mv`.
    fn key(&mut self, mv: &M) -> Self::Key;
}

impl<M, K, F> TabuKey<M> for F
where
    K: Copy + PartialEq,
    F: FnMut(&M) -> K,
{
    type Key = K;

    fn key(&mut self, mv: &M) -> K {
        self(mv)
    }
}

/// The counters of a tabu search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TabuState<E> {
    /// Iterations completed.
    pub iterations: u64,
    /// Candidates scored.
    pub candidates: u64,
    /// Iterations that made a move; the others found no admissible candidate.
    pub moves: u64,
    /// Moves made although their key was tabu, because they reached a new best.
    pub aspirations: u64,
    /// Energy of the current state.
    pub energy: E,
    /// Lowest energy seen so far.
    pub best_energy: E,
}

/// The best admissible candidate of the iteration under way.
struct Choice<M, E, K> {
    /// The move.
    mv: M,
    /// Its energy change.
    delta: E,
    /// Its tabu key.
    key: K,
    /// Whether it is admissible only through aspiration.
    aspirated: bool,
}

/// A resumable tabu search with a memory of the last `N` move keys.
///
/// `F` is the [`TabuKey`] function and `B` the best-state tracker, [`EnergyOnly`] by
/// default or a [`Checkpoint`](crate::Checkpoint) to keep the best state.
pub struct TabuSearch<P: TransactionalProblem, F: TabuKey<P::Move>, const N: usize, B = EnergyOnly>
{
    /// Maps a move to its key.
    keys: F,
    /// The keys of the last `N` moves made, oldest overwritten first.
    memory: [Option<F::Key>; N],
    /// Slot of `memory` the next key goes into.
    next_slot: usize,
    /// Candidates scored per iteration. Positive.
    candidates: u32,
    /// Candidates of the iteration under way already scored.
    scored: u32,
    /// The best admissible candidate of the iteration under way.
    choice: Option<Choice<P::Move, P::Energy, F::Key>>,
    /// A drawn candidate that did not fit into the last budget, kept for the next call.
    pending: Option<P::Move>,
    /// What to keep when a new best state is reached.
    best: B,
    /// Counters and energies.
    state: TabuState<P::Energy>,
    /// Number of iterations after which the search is complete; `None` for no limit.
    iteration_limit: Option<u64>,
}

impl<P, F, const N: usize> TabuSearch<P, F, N, EnergyOnly>
where
    P: TransactionalProblem,
    F: TabuKey<P::Move>,
{
    /// Creates a search that scores `candidates` moves per iteration and tracks the best
    /// energy only.
    ///
    /// # Errors
    ///
    /// See [`with_tracker`](Self::with_tracker).
    pub fn new(candidates: u32, keys: F, problem: &P) -> Result<Self, Error> {
        Self::with_tracker(candidates, keys, problem, EnergyOnly)
    }
}

impl<P, F, const N: usize, B> TabuSearch<P, F, N, B>
where
    P: TransactionalProblem,
    F: TabuKey<P::Move>,
    B: BestTracker<P>,
{
    /// Creates a search with a custom best-state tracker.
    ///
    /// Evaluates the energy once and records the initial state with the tracker.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if `candidates` is zero.
    /// - [`Error::NonFiniteEnergy`] if the initial energy is NaN.
    pub fn with_tracker(candidates: u32, keys: F, problem: &P, mut best: B) -> Result<Self, Error> {
        if candidates == 0 {
            return Err(Error::InvalidParameter);
        }

        let energy = meter::checked_energy(problem)?;
        best.record(problem);

        Ok(Self {
            keys,
            memory: [None; N],
            next_slot: 0,
            candidates,
            scored: 0,
            choice: None,
            pending: None,
            best,
            state: TabuState {
                iterations: 0,
                candidates: 0,
                moves: 0,
                aspirations: 0,
                energy,
                best_energy: energy,
            },
            iteration_limit: None,
        })
    }

    /// Ends the search after `limit` iterations.
    #[must_use]
    pub const fn with_iteration_limit(mut self, limit: u64) -> Self {
        self.iteration_limit = Some(limit);
        self
    }

    /// Returns the counters and energies.
    #[must_use]
    pub const fn state(&self) -> &TabuState<P::Energy> {
        &self.state
    }

    /// Returns the best-state tracker.
    #[must_use]
    pub const fn best(&self) -> &B {
        &self.best
    }

    /// Returns `true` once the iteration limit, if any, has been reached.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.iteration_limit
            .is_some_and(|limit| self.state.iterations >= limit)
    }

    /// Returns `true` if `key` is among the keys of the last `N` moves.
    #[must_use]
    pub fn is_tabu(&self, key: F::Key) -> bool {
        self.memory.contains(&Some(key))
    }

    /// Scores candidates and makes moves until the budget or the iteration limit stops.
    ///
    /// `proposal` draws the candidates. Any [`Proposal`] will do; a stateful one that
    /// walks through a whole neighbourhood in order turns the sampled candidate list into
    /// a full scan.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if a candidate's energy change is NaN. Its trial
    /// is rolled back and it is not counted.
    pub fn advance<Q, R>(
        &mut self,
        problem: &mut P,
        proposal: &mut Q,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        Q: Proposal<P>,
        R: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            if !budget.can_afford(CHEAPEST) {
                break StopReason::BudgetExhausted;
            }

            let step = if self.scored < self.candidates {
                self.score_next(problem, proposal, rng, budget)?
            } else {
                self.make_choice(problem, budget)?
            };

            let Some(cost) = step else {
                break StopReason::BudgetExhausted;
            };

            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Scores one candidate and keeps it if it is the best admissible one so far.
    ///
    /// Returns its cost, or `None` if it did not fit into `budget` and was kept pending.
    fn score_next<Q, R>(
        &mut self,
        problem: &mut P,
        proposal: &mut Q,
        rng: &mut R,
        budget: &Budget,
    ) -> Result<Option<Work>, Error>
    where
        Q: Proposal<P>,
        R: Rng + ?Sized,
    {
        let mv = match self.pending.take() {
            Some(mv) => mv,
            None => proposal.propose(problem, rng),
        };

        let Some(begun) = meter::begin(problem, &mv, budget)? else {
            self.pending = Some(mv);
            return Ok(None);
        };

        problem.rollback(begun.trial);
        self.scored += 1;
        self.state.candidates += 1;
        self.consider(mv, begun.evaluation.delta);

        Ok(Some(begun.cost))
    }

    /// Keeps `mv` as the choice of this iteration if it is admissible and better.
    fn consider(&mut self, mv: P::Move, delta: P::Energy) {
        let key = self.keys.key(&mv);
        let reaches_best = self.state.energy.add_delta(delta) < self.state.best_energy;
        let tabu = self.is_tabu(key);

        if tabu && !reaches_best {
            return;
        }

        let better = self
            .choice
            .as_ref()
            .is_none_or(|choice| delta < choice.delta);

        if better {
            self.choice = Some(Choice {
                mv,
                delta,
                key,
                aspirated: tabu,
            });
        }
    }

    /// Makes the chosen move of the finished iteration, if there is one.
    ///
    /// Returns the cost of the second evaluation, or `None` if it did not fit into
    /// `budget`; the iteration is then finished by the next call.
    fn make_choice(&mut self, problem: &mut P, budget: &Budget) -> Result<Option<Work>, Error> {
        let Some(choice) = self.choice.take() else {
            self.finish_iteration();
            return Ok(Some(Work::ZERO));
        };

        let Some(begun) = meter::begin(problem, &choice.mv, budget)? else {
            self.choice = Some(choice);
            return Ok(None);
        };

        let delta = begun.evaluation.delta;
        problem.commit(&choice.mv, begun.trial, delta);
        self.remember(choice.key);
        self.state.moves += 1;
        self.state.aspirations += u64::from(choice.aspirated);
        self.state.energy = self.state.energy.add_delta(delta);

        if self.state.energy < self.state.best_energy {
            self.state.best_energy = self.state.energy;
            self.best.record(problem);
        }

        self.finish_iteration();

        Ok(Some(Work::new(0, 1, begun.cost.work_units)))
    }

    /// Writes `key` into the memory, overwriting the oldest key once it is full.
    fn remember(&mut self, key: F::Key) {
        if N == 0 {
            return;
        }

        self.memory[self.next_slot] = Some(key);
        self.next_slot = (self.next_slot + 1) % N;
    }

    /// Counts the iteration and resets the candidate list.
    const fn finish_iteration(&mut self) {
        self.state.iterations += 1;
        self.scored = 0;
    }
}
