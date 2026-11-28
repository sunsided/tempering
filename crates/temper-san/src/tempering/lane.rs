//! One rung of the ladder at work: the Metropolis kernel of a single replica.

use rand_core::Rng;

use crate::proposal::{LogProbabilityOf, TemperatureOf};
use crate::{
    BestTracker, Energy, Error, Evaluation, HastingsProposal, Proposed, Stats,
    TransactionalProblem, Work,
};

/// A proposal drawn for problem `P`, with its log-probabilities.
pub(super) type ProposedFor<P> = Proposed<<P as TransactionalProblem>::Move, LogProbabilityOf<P>>;

/// The bookkeeping of one rung.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct RungBook<E> {
    /// Energy of the replica currently at this rung.
    pub energy: E,
    /// Lowest energy any replica had while it was at this rung.
    pub best_energy: E,
    /// Outcome counters of the proposals decided at this rung.
    pub stats: Stats,
    /// Proposals decided at this rung in the current round. At most the sweep length.
    pub done: u32,
}

impl<E: Energy> RungBook<E> {
    /// Creates the book of a rung whose replica starts at `energy`.
    pub fn new(energy: E) -> Self {
        Self {
            energy,
            best_energy: energy,
            stats: Stats::default(),
            done: 0,
        }
    }

    /// Records the current energy as the best of this rung if it is strictly lower.
    ///
    /// Returns `true` if it was.
    pub fn note_if_best(&mut self) -> bool {
        if self.energy >= self.best_energy {
            return false;
        }

        self.best_energy = self.energy;
        self.stats.new_bests += 1;

        true
    }
}

/// Everything one rung needs to process proposals, borrowed for the duration.
///
/// The lanes of different rungs share nothing, which is what lets an executor run them on
/// separate threads without changing the result.
pub(super) struct Lane<'a, P: TransactionalProblem, B> {
    /// The replica currently at this rung.
    pub state: &'a mut P,
    /// The bookkeeping of this rung.
    pub book: &'a mut RungBook<P::Energy>,
    /// The best-state tracker of this rung.
    pub tracker: &'a mut B,
    /// The temperature of this rung.
    pub temperature: TemperatureOf<P>,
}

impl<P, B> Lane<'_, P, B>
where
    P: TransactionalProblem,
    B: BestTracker<P>,
{
    /// Decides the open trial of `proposed` and commits or rolls it back.
    ///
    /// On an error from the acceptance rule the trial is rolled back and nothing is counted.
    pub fn conclude<R: Rng + ?Sized>(
        &mut self,
        proposed: ProposedFor<P>,
        trial: P::Trial,
        evaluation: Evaluation<P::Energy>,
        rng: &mut R,
    ) -> Result<(), Error> {
        let Proposed {
            mv,
            log_q_forward,
            log_q_reverse,
        } = proposed;
        let delta = evaluation.delta;
        let decided = P::Energy::accept(delta, self.temperature, log_q_forward, log_q_reverse, rng);

        let accepted = match decided {
            Ok(accepted) => accepted,
            Err(error) => {
                self.state.rollback(trial);
                return Err(error);
            }
        };

        self.book.done += 1;

        if accepted {
            self.state.commit(&mv, trial, delta);
            self.count_accepted(delta);
        } else {
            self.state.rollback(trial);
            self.book.stats.rejected += 1;
        }

        Ok(())
    }

    /// Processes the proposals this rung still owes the current round, without a budget.
    ///
    /// Returns what they cost. This is the unit of work a parallel executor hands to a
    /// thread; it performs exactly the proposals the sequential path would.
    #[cfg_attr(
        not(feature = "std"),
        expect(dead_code, reason = "used by the std executor")
    )]
    pub fn finish_sweep<Q, R>(
        &mut self,
        proposal: &mut Q,
        rng: &mut R,
        sweep: u32,
    ) -> Result<Work, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        while self.book.done < sweep {
            let proposed = proposal.propose_at(self.state, self.temperature, rng);
            let (trial, evaluation) = self.state.begin(&proposed.mv);

            self.conclude(proposed, trial, evaluation, rng)?;
            spent = spent.saturating_add(Work::new(1, 1, evaluation.work_units.max(1)));
        }

        Ok(spent)
    }

    /// Updates energy, counters and the best state of the rung after a move was committed.
    fn count_accepted(&mut self, delta: P::Energy) {
        self.book.energy = self.book.energy.add_delta(delta);
        self.book.stats.accepted += 1;

        if delta > P::Energy::ZERO {
            self.book.stats.uphill += 1;
        }

        if self.book.note_if_best() {
            self.tracker.record(self.state);
        }
    }
}
