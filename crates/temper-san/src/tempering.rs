//! Parallel tempering: several replicas at different temperatures that exchange states.
//!
//! A single annealing run has to choose between a temperature that is high enough to cross
//! barriers and one that is low enough to settle. Parallel tempering, also called replica
//! exchange, runs both at once: `N` replicas of the problem sit on a *ladder* of fixed
//! temperatures. Each replica is a Metropolis chain at the temperature of its rung. At
//! regular intervals, neighbors on the ladder may exchange their states, with a probability
//! that keeps every rung sampling its own Boltzmann distribution. Good states found by the
//! hot, mobile replicas thereby travel down to the cold rung, which refines them.
//!
//! ```mermaid
//! flowchart LR
//!     subgraph round [one round]
//!         direction LR
//!         S["sweep: every rung processes<br/>`sweep` proposals"] --> X["exchange: neighboring rungs<br/>may swap replicas"]
//!     end
//!     X -->|next round, other pairs| S
//! ```
//!
//! # What this implementation guarantees
//!
//! - **No heap, fixed size.** The number of replicas is the const parameter `N`. The states
//!   are a caller-provided `[P; N]`; an exchange swaps two indices, never two states.
//! - **Deterministic scheduling.** Rungs sweep in order, then pairs `(0, 1), (2, 3), …` are
//!   offered an exchange in even rounds and `(1, 2), (3, 4), …` in odd rounds.
//! - **One random stream per rung.** Each rung draws its moves from its own generator, and
//!   the exchanges draw from a separate one. A rung's stream therefore does not depend on
//!   what other rungs do, which is the property that makes a parallel executor possible.
//! - **The sequential run is the reference.** [`ParallelTempering::advance`] is plain
//!   sequential code. With the `std` feature, `advance_parallel` runs the sweeps of a round
//!   on scoped threads and produces bit for bit the same result.
//! - **Budgets as everywhere else.** A run can be advanced in slices of any size, is never
//!   overdrawn and takes the same path however it is sliced.

mod ladder;
mod lane;
#[cfg(feature = "std")]
mod parallel;
#[cfg(feature = "serde")]
mod persist;
mod swap;

pub use ladder::{fixed_geometric_ladder, geometric_ladder};
pub(crate) use swap::accept_swap_real;
pub use swap::{accept_swap_integer, log_swap_acceptance};

use core::borrow::BorrowMut;
use core::num::NonZeroU32;

use rand_core::Rng;

use self::lane::{Lane, ProposedFor, RungBook};
#[cfg(feature = "serde")]
use crate::proposal::LogProbabilityOf;
use crate::proposal::TemperatureOf;
use crate::{
    BestTracker, Budget, Checkpoint, Energy, EnergyOnly, Error, HastingsProposal, Progress,
    Snapshot, Stats, StopReason, TransactionalProblem, Work,
};

/// How often two neighboring rungs were offered an exchange, and how often they took it.
///
/// An acceptance rate far below about 20 % means the two temperatures are too far apart
/// for states to travel between them; add a rung or narrow the ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SwapStats {
    /// Exchanges offered to the pair.
    pub attempted: u64,
    /// Exchanges the pair accepted.
    pub accepted: u64,
}

/// Why the inner loop of a run returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Halt {
    /// The round limit was reached.
    Completed,
    /// The budget cannot pay for the next proposal.
    BudgetExhausted,
    /// A round was completed and the caller asked to stop there.
    RoundEnd,
}

/// How far the inner loop of a run may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extent {
    /// Until the budget or the round limit stops it.
    Unbounded,
    /// At most to the end of the current round.
    RoundEnd,
}

/// A parallel-tempering run over `N` replicas that can be advanced in arbitrary slices.
///
/// The run owns the ladder, the bookkeeping and the best-state trackers. Like the
/// [`Annealer`](crate::Annealer) it does *not* own the states, the proposals or the random
/// number generators; those are passed to every call.
///
/// # Rungs and replicas
///
/// A *rung* is a position on the ladder with a fixed temperature; rung zero is
/// conventionally the coldest. A *replica* is one element of the caller's state array. An
/// exchange changes which replica sits at which rung; [`replica_at`](Self::replica_at)
/// tells. The answer of a run is usually the replica at rung zero, see
/// [`coldest`](Self::coldest), or the best state any rung has seen, see
/// [`best_energy`](Self::best_energy) and [`best_snapshot`](Self::best_snapshot).
///
/// Proposals and generators are per rung, not per replica: `proposals[r]` and `rngs[r]`
/// always serve rung `r`, whichever replica sits there.
///
/// # Checkpoints
///
/// With the `serde` feature the run implements `Serialize` and `Deserialize`. Save it with
/// the replicas and all generators to continue bit-identically later. Reading checks that
/// the rung assignment is a permutation and the sweep is not zero.
///
/// # Type parameters
///
/// - `P`: the problem, any [`TransactionalProblem`]. Never cloned.
/// - `N`: the number of replicas and rungs.
/// - `B`: the [`BestTracker`] of each rung; [`EnergyOnly`] unless created with
///   [`with_checkpoints`](Self::with_checkpoints).
///
/// # Examples
///
/// Four replicas of a double-well problem; the cold one alone would stay in the wrong well.
///
/// ```
/// use core::num::NonZeroU32;
/// use rand_core::Rng;
/// use temper_san::rng::Xoshiro256PlusPlus;
/// use temper_san::{
///     Budget, Evaluation, ParallelTempering, Proposal, ReversibleProblem, Symmetric,
///     geometric_ladder,
/// };
///
/// /// A position on a line with a shallow well at 10 and a deep one at 60.
/// #[derive(Clone, Copy)]
/// struct Wells(i32);
///
/// impl Wells {
///     /// Returns the energy at `position`.
///     fn at(position: i32) -> f64 {
///         let shallow = f64::from((position - 10).pow(2)) * 0.05;
///         let deep = f64::from((position - 60).pow(2)) * 0.05 - 8.0;
///
///         shallow.min(deep)
///     }
/// }
///
/// impl ReversibleProblem for Wells {
///     type Move = i32;
///     type Undo = i32;
///     type Energy = f64;
///
///     fn energy(&self) -> f64 {
///         Self::at(self.0)
///     }
///
///     fn evaluate(&self, step: &i32) -> Evaluation<f64> {
///         Evaluation::new(Self::at(self.0 + step) - Self::at(self.0))
///     }
///
///     fn apply(&mut self, step: &i32, _delta: f64) -> i32 {
///         self.0 += step;
///         -step
///     }
///
///     fn undo(&mut self, step: i32) {
///         self.0 += step;
///     }
/// }
///
/// /// Steps one unit left or right.
/// #[derive(Clone, Copy)]
/// struct Nudge;
///
/// impl Proposal<Wells> for Nudge {
///     fn propose<R: Rng + ?Sized>(&mut self, _: &Wells, rng: &mut R) -> i32 {
///         if rng.next_u32() & 1 == 0 { 1 } else { -1 }
///     }
/// }
///
/// let mut replicas = [Wells(10); 4];
/// let mut proposals = [Symmetric(Nudge); 4];
/// let mut rngs = Xoshiro256PlusPlus::seed_from_u64(1).streams::<4>();
/// let mut swap_rng = Xoshiro256PlusPlus::seed_from_u64(2);
///
/// let ladder = geometric_ladder(0.2, 30.0)?;
/// let sweep = NonZeroU32::new(10).expect("ten is not zero");
/// let mut run = ParallelTempering::new(ladder, sweep, &replicas)?.with_round_limit(2_000);
///
/// let mut budget = Budget::Steps(u32::MAX);
/// run.advance(&mut replicas, &mut proposals, &mut rngs, &mut swap_rng, &mut budget)?;
///
/// // The cold replica ended up in the deep well, which it could not have reached alone.
/// assert!((run.coldest(&replicas).0 - 60).abs() <= 3);
/// assert_eq!(run.best_energy(), -8.0);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::ParallelTemperingParts<P, N, B>",
        bound(
            serialize = "B: serde::Serialize, TemperatureOf<P>: serde::Serialize, P::Energy: serde::Serialize, P::Move: serde::Serialize, LogProbabilityOf<P>: serde::Serialize",
            deserialize = "B: serde::Deserialize<'de>, TemperatureOf<P>: serde::Deserialize<'de>, P::Energy: serde::Deserialize<'de>, P::Move: serde::Deserialize<'de>, LogProbabilityOf<P>: serde::Deserialize<'de>"
        )
    )
)]
pub struct ParallelTempering<P: TransactionalProblem, const N: usize, B = EnergyOnly> {
    /// The temperature of each rung. Fixed for the whole run.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))]
    ladder: [TemperatureOf<P>; N],
    /// The bookkeeping of each rung.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))]
    rungs: [RungBook<P::Energy>; N],
    /// The best-state tracker of each rung.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))]
    trackers: [B; N],
    /// Index into the caller's state array of the replica at each rung. A permutation.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))]
    replica_at: [usize; N],
    /// Exchange counters; entry `r` belongs to the pair of rungs `r` and `r + 1`.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))]
    swaps: [SwapStats; N],
    /// Number of proposals each rung processes per round. Not zero.
    sweep: u32,
    /// Number of completed rounds; also the index of the current round.
    round: u64,
    /// Number of rounds after which the run is complete; `None` for no limit.
    round_limit: Option<u64>,
    /// A proposal of the first unfinished rung that did not fit into the last budget.
    ///
    /// It was drawn for that rung's replica and temperature and is decided there: exchanges
    /// only happen once no rung is unfinished, so nothing can move the replica to another
    /// rung while a proposal is pending. Hastings corrections rely on this.
    pending: Option<ProposedFor<P>>,
}

impl<P, const N: usize> ParallelTempering<P, N, EnergyOnly>
where
    P: TransactionalProblem,
{
    /// Creates a run that tracks best energies but keeps no copy of a best state.
    ///
    /// Replica `r` starts at rung `r`. Each rung processes `sweep` proposals per round.
    /// Evaluates [`TransactionalProblem::energy`] once per replica.
    ///
    /// The order of `ladder` is the caller's: it is not checked, because a temperature need
    /// not have an order (for a lexicographic energy it is an array). The exchange rule is
    /// correct for any order, and rungs of equal temperature always exchange. Only the
    /// names are conventions: with a ladder that does not ascend,
    /// [`coldest`](Self::coldest) is simply the replica at rung zero.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if `N` is zero.
    /// - [`Error::InvalidTemperature`] if a temperature of the ladder is not valid for the
    ///   energy type.
    /// - [`Error::NonFiniteEnergy`] if an initial energy is NaN.
    pub fn new(
        ladder: [TemperatureOf<P>; N],
        sweep: NonZeroU32,
        states: &[P; N],
    ) -> Result<Self, Error> {
        Self::with_trackers(ladder, sweep, states, [EnergyOnly; N])
    }
}

impl<P, const N: usize, T> ParallelTempering<P, N, Checkpoint<T>>
where
    P: TransactionalProblem + Snapshot,
    T: BorrowMut<P::Snapshot>,
{
    /// Creates a run in which every rung copies its best state into its own storage.
    ///
    /// `storage` is caller-provided memory for `N` saved states, one per rung, as described
    /// at [`Annealer::with_checkpoint`](crate::Annealer::with_checkpoint). One per rung is
    /// what keeps the rungs independent of each other, and with that the parallel executor
    /// exact.
    ///
    /// # Errors
    ///
    /// Same as [`new`](ParallelTempering::new).
    pub fn with_checkpoints(
        ladder: [TemperatureOf<P>; N],
        sweep: NonZeroU32,
        states: &[P; N],
        storage: [T; N],
    ) -> Result<Self, Error> {
        Self::with_trackers(ladder, sweep, states, storage.map(Checkpoint::new))
    }

    /// Returns the saved state with the lowest energy any rung has seen.
    #[must_use]
    pub fn best_snapshot(&self) -> &P::Snapshot {
        self.trackers[self.best_rung()].snapshot().borrow()
    }
}

impl<P, const N: usize, B> ParallelTempering<P, N, B>
where
    P: TransactionalProblem,
    B: BestTracker<P>,
{
    /// Creates a run with one custom best-state tracker per rung.
    ///
    /// # Errors
    ///
    /// Same as [`new`](ParallelTempering::new).
    pub fn with_trackers(
        ladder: [TemperatureOf<P>; N],
        sweep: NonZeroU32,
        states: &[P; N],
        mut trackers: [B; N],
    ) -> Result<Self, Error> {
        if N == 0 {
            return Err(Error::InvalidParameter);
        }

        ladder
            .into_iter()
            .try_for_each(P::Energy::check_temperature)?;

        let energies = states.each_ref().map(TransactionalProblem::energy);

        if energies.iter().any(|energy| energy.is_nan()) {
            return Err(Error::NonFiniteEnergy);
        }

        for (tracker, state) in trackers.iter_mut().zip(states) {
            tracker.record(state);
        }

        Ok(Self {
            ladder,
            rungs: energies.map(RungBook::new),
            trackers,
            replica_at: core::array::from_fn(|rung| rung),
            swaps: [SwapStats::default(); N],
            sweep: sweep.get(),
            round: 0,
            round_limit: None,
            pending: None,
        })
    }

    /// Ends the run after `limit` rounds in total.
    ///
    /// [`advance`](Self::advance) then reports [`StopReason::Completed`] instead of working
    /// past the limit.
    #[must_use]
    pub const fn with_round_limit(mut self, limit: u64) -> Self {
        self.round_limit = Some(limit);
        self
    }

    /// Returns the temperature of each rung.
    #[must_use]
    pub const fn ladder(&self) -> &[TemperatureOf<P>; N] {
        &self.ladder
    }

    /// Returns the number of completed rounds.
    #[must_use]
    pub const fn round(&self) -> u64 {
        self.round
    }

    /// Returns the number of proposals each rung processes per round.
    #[must_use]
    pub const fn sweep(&self) -> u32 {
        self.sweep
    }

    /// Returns the total number of proposals decided so far, over all rungs.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.rungs
            .iter()
            .map(|book| book.stats.proposals())
            .fold(0, u64::saturating_add)
    }

    /// Returns `true` once the round limit, if any, has been reached.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.round_limit.is_some_and(|limit| self.round >= limit)
    }

    /// Returns `true` if a drawn proposal is waiting for a budget it fits into.
    #[must_use]
    pub const fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Returns the index, in the caller's state array, of the replica at `rung`.
    ///
    /// # Panics
    ///
    /// Panics if `rung` is not below `N`.
    #[must_use]
    pub const fn replica_at(&self, rung: usize) -> usize {
        self.replica_at[rung]
    }

    /// Returns the replica at rung zero, by convention the coldest.
    ///
    /// # Panics
    ///
    /// Never for a run that was constructed, because `N` is then not zero.
    #[must_use]
    pub const fn coldest<'a>(&self, states: &'a [P; N]) -> &'a P {
        &states[self.replica_at[0]]
    }

    /// Returns the tracked energy of the replica at `rung`.
    ///
    /// # Panics
    ///
    /// Panics if `rung` is not below `N`.
    #[must_use]
    pub const fn energy(&self, rung: usize) -> P::Energy {
        self.rungs[rung].energy
    }

    /// Returns the outcome counters of the proposals decided at `rung`.
    ///
    /// # Panics
    ///
    /// Panics if `rung` is not below `N`.
    #[must_use]
    pub const fn rung_stats(&self, rung: usize) -> &Stats {
        &self.rungs[rung].stats
    }

    /// Returns the exchange counters of the pair of rungs `lower` and `lower + 1`.
    ///
    /// # Panics
    ///
    /// Panics if `lower + 1` is not below `N`.
    #[must_use]
    pub const fn swap_stats(&self, lower: usize) -> SwapStats {
        assert!(lower + 1 < N, "the pair must lie on the ladder");

        self.swaps[lower]
    }

    /// Returns the best-state tracker of `rung`.
    ///
    /// # Panics
    ///
    /// Panics if `rung` is not below `N`.
    #[must_use]
    pub const fn tracker(&self, rung: usize) -> &B {
        &self.trackers[rung]
    }

    /// Returns the lowest energy any replica has had at any rung, including the start.
    #[must_use]
    pub fn best_energy(&self) -> P::Energy {
        self.rungs[self.best_rung()].best_energy
    }

    /// Returns the rung that has seen the lowest energy; the lowest such rung on a tie.
    #[must_use]
    pub fn best_rung(&self) -> usize {
        let mut best = 0;

        for (rung, book) in self.rungs.iter().enumerate() {
            if book.best_energy < self.rungs[best].best_energy {
                best = rung;
            }
        }

        best
    }

    /// Re-reads every energy after the states were changed from outside.
    ///
    /// Replaces the tracked energy of each rung by a fresh
    /// [`TransactionalProblem::energy`] of its replica, discards a pending proposal, and
    /// records new bests. Also sheds accumulated rounding error on long floating-point
    /// runs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if an energy is NaN. The run is unchanged in that
    /// case.
    pub fn resync(&mut self, states: &[P; N]) -> Result<(), Error> {
        let energies = self.replica_at.map(|replica| states[replica].energy());

        if energies.iter().any(|energy| energy.is_nan()) {
            return Err(Error::NonFiniteEnergy);
        }

        self.pending = None;

        for (rung, energy) in energies.into_iter().enumerate() {
            self.rungs[rung].energy = energy;
            self.note_if_best(rung, states);
        }

        Ok(())
    }

    /// Processes proposals and exchanges until the budget or the round limit stops the run.
    ///
    /// Within a round, rung zero processes its `sweep` proposals first, then rung one, and
    /// so on; then the exchanges of the round are decided. Rung `r` uses `proposals[r]` and
    /// `rngs[r]`; exchanges use `swap_rng`. Give every rung a stream of its own, for example
    /// from [`Xoshiro256PlusPlus::streams`](crate::rng::Xoshiro256PlusPlus::streams).
    ///
    /// Every proposal costs one step, one evaluation and the work units its evaluation
    /// reports, exactly as in [`Annealer::advance`](crate::Annealer::advance), including
    /// the handling of a proposal that does not fit into a work-unit budget. Exchanges are
    /// free: they compare energies that are already known.
    ///
    /// # Errors
    ///
    /// Reports what [`Energy::accept`] and [`Energy::accept_swap`] report. A proposal that
    /// failed to be decided is rolled back, dropped and not charged; everything before it
    /// stays. No [`Progress`] is returned in that case.
    pub fn advance<Q, R, X>(
        &mut self,
        states: &mut [P; N],
        proposals: &mut [Q; N],
        rngs: &mut [R; N],
        swap_rng: &mut X,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng,
        X: Rng + ?Sized,
    {
        let (spent, halt) =
            self.run(states, proposals, rngs, swap_rng, budget, Extent::Unbounded)?;
        let stop = match halt {
            Halt::Completed => StopReason::Completed,
            Halt::BudgetExhausted | Halt::RoundEnd => StopReason::BudgetExhausted,
        };

        Ok(Progress::new(spent, stop))
    }

    /// The sequential state machine behind [`advance`](Self::advance).
    fn run<Q, R, X>(
        &mut self,
        states: &mut [P; N],
        proposals: &mut [Q; N],
        rngs: &mut [R; N],
        swap_rng: &mut X,
        budget: &mut Budget,
        extent: Extent,
    ) -> Result<(Work, Halt), Error>
    where
        Q: HastingsProposal<P>,
        R: Rng,
        X: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        let halt = loop {
            if self.is_complete() {
                break Halt::Completed;
            }

            let Some(rung) = self.unfinished_rung() else {
                self.exchange(states, swap_rng)?;

                if extent == Extent::RoundEnd {
                    break Halt::RoundEnd;
                }

                continue;
            };

            if !budget.can_afford(Work::new(1, 1, 1)) {
                break Halt::BudgetExhausted;
            }

            let tools = (&mut proposals[rung], &mut rngs[rung]);

            match self.process_one(rung, states, tools, budget)? {
                Some(cost) => spent = spent.saturating_add(cost),
                None => break Halt::BudgetExhausted,
            }
        };

        Ok((spent, halt))
    }

    /// Returns the first rung that still owes proposals to the current round.
    fn unfinished_rung(&self) -> Option<usize> {
        self.rungs.iter().position(|book| book.done < self.sweep)
    }

    /// Processes one proposal at `rung` if the budget covers it, with the proposal and the
    /// generator of that rung.
    ///
    /// Returns its cost, or `None` if it did not fit. In that case the trial is rolled
    /// back, nothing is charged, and the proposal is kept as pending: the next call begins
    /// the same proposal again without drawing from the generator. This is the same
    /// treatment as in [`Annealer::advance`](crate::Annealer::advance).
    fn process_one<Q, R>(
        &mut self,
        rung: usize,
        states: &mut [P; N],
        (proposal, stream): (&mut Q, &mut R),
        budget: &mut Budget,
    ) -> Result<Option<Work>, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng,
    {
        let temperature = self.ladder[rung];
        let state = &mut states[self.replica_at[rung]];

        let proposed = match self.pending.take() {
            Some(pending) => pending,
            None => proposal.propose_at(state, temperature, stream),
        };
        let (trial, evaluation) = state.begin(&proposed.mv);
        let cost = Work::new(1, 1, evaluation.work_units.max(1));

        if !budget.can_afford(cost) {
            state.rollback(trial);
            self.pending = Some(proposed);

            return Ok(None);
        }

        let mut lane = Lane {
            state,
            book: &mut self.rungs[rung],
            tracker: &mut self.trackers[rung],
            temperature,
        };
        lane.conclude(proposed, trial, evaluation, stream)?;
        budget.charge(cost)?;

        Ok(Some(cost))
    }

    /// Decides the exchanges of the current round and starts the next one.
    ///
    /// Even rounds offer an exchange to the pairs starting at rung zero, odd rounds to the
    /// pairs starting at rung one. Alternating lets a state travel the whole ladder.
    fn exchange<X: Rng + ?Sized>(&mut self, states: &[P; N], rng: &mut X) -> Result<(), Error> {
        let mut lower = usize::from(self.round % 2 == 1);

        while lower + 1 < N {
            self.offer_exchange(lower, states, rng)?;
            lower += 2;
        }

        for book in &mut self.rungs {
            book.done = 0;
        }

        self.round += 1;

        Ok(())
    }

    /// Offers the rungs `lower` and `lower + 1` an exchange of their replicas.
    fn offer_exchange<X: Rng + ?Sized>(
        &mut self,
        lower: usize,
        states: &[P; N],
        rng: &mut X,
    ) -> Result<(), Error> {
        let upper = lower + 1;
        let difference = self.rungs[lower].energy - self.rungs[upper].energy;
        let accepted =
            P::Energy::accept_swap(difference, self.ladder[lower], self.ladder[upper], rng)?;

        self.swaps[lower].attempted += 1;

        if !accepted {
            return Ok(());
        }

        self.swaps[lower].accepted += 1;
        self.replica_at.swap(lower, upper);

        let lower_energy = self.rungs[lower].energy;
        self.rungs[lower].energy = self.rungs[upper].energy;
        self.rungs[upper].energy = lower_energy;

        self.note_if_best(lower, states);
        self.note_if_best(upper, states);

        Ok(())
    }

    /// Records the replica at `rung` with the rung's tracker if it is the rung's new best.
    fn note_if_best(&mut self, rung: usize, states: &[P; N]) {
        if self.rungs[rung].note_if_best() {
            self.trackers[rung].record(&states[self.replica_at[rung]]);
        }
    }
}
