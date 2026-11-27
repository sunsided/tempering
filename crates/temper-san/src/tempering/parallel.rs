//! The threaded executor of parallel tempering. Needs the `std` feature.

use std::thread::{self, ScopedJoinHandle};

use rand_core::Rng;

use super::lane::Lane;
use super::{Extent, Halt, ParallelTempering};
use crate::proposal::TemperatureOf;
use crate::{
    BestTracker, Budget, Cost, Error, HastingsProposal, Progress, StopReason, TransactionalProblem,
};

impl<P, const N: usize, B> ParallelTempering<P, N, B>
where
    P: TransactionalProblem + Send,
    P::Energy: Send,
    TemperatureOf<P>: Send,
    B: BestTracker<P> + Send,
{
    /// Like [`advance`](Self::advance), with the sweeps of each round on separate threads.
    ///
    /// The result is bit for bit that of `advance` with the same arguments: the same
    /// states, counters, generator positions and remaining budget. Threads only change who
    /// executes a rung's sweep, never what the sweep does, because a rung reads nothing but
    /// its own replica, proposal, generator and tracker. Exchanges are decided on the
    /// calling thread, in the same order as in the sequential run.
    ///
    /// A round runs in parallel when the budget is certain to cover all of it, which is
    /// known up front for [`Budget::Steps`] and [`Budget::Evaluations`]. A round that was
    /// started earlier, a round the budget covers only in part, and every round under
    /// [`Budget::WorkUnits`] is processed sequentially.
    ///
    /// One scoped thread is spawned per rung and round, so this pays off when a sweep costs
    /// much more than starting a thread: long sweeps or expensive evaluations.
    ///
    /// # Errors
    ///
    /// Reports what [`advance`](Self::advance) reports. If several rungs fail in the same
    /// round, the error of the lowest rung is returned. Unlike in the sequential run, the
    /// rungs above it have then already processed their sweeps of that round.
    ///
    /// # Panics
    ///
    /// A panic in a problem, proposal or generator on a worker thread is resumed on the
    /// calling thread.
    pub fn advance_parallel<Q, R, X>(
        &mut self,
        states: &mut [P; N],
        proposals: &mut [Q; N],
        rngs: &mut [R; N],
        swap_rng: &mut X,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        Q: HastingsProposal<P> + Send,
        R: Rng + Send,
        X: Rng + ?Sized,
    {
        let mut spent = Cost::ZERO;

        loop {
            if self.is_complete() {
                return Ok(Progress::new(spent, StopReason::Completed));
            }

            if self.is_mid_round() || !self.round_fits(budget) {
                let (cost, halt) =
                    self.run(states, proposals, rngs, swap_rng, budget, Extent::RoundEnd)?;
                spent = spent.saturating_add(cost);

                match halt {
                    Halt::RoundEnd => continue,
                    Halt::Completed => return Ok(Progress::new(spent, StopReason::Completed)),
                    Halt::BudgetExhausted => {
                        return Ok(Progress::new(spent, StopReason::BudgetExhausted));
                    }
                }
            }

            let cost = self.sweep_on_threads(states, proposals, rngs)?;
            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
            self.exchange(states, swap_rng)?;
        }
    }

    /// Returns `true` if the current round has been started.
    fn is_mid_round(&self) -> bool {
        self.pending.is_some() || self.rungs.iter().any(|book| book.done > 0)
    }

    /// Returns `true` if `budget` is certain to cover a whole round.
    ///
    /// The threaded path charges the round's cost after the fact, which is only sound
    /// because of this check: a proposal costs exactly one step and one evaluation, and
    /// work budgets, whose cost is not known in advance, never take that path. The check
    /// counts a full round, so it must only be consulted when no round is in progress; see
    /// [`is_mid_round`](Self::is_mid_round), which also covers a pending proposal.
    fn round_fits(&self, budget: &Budget) -> bool {
        let proposals = (N as u64).saturating_mul(u64::from(self.sweep));

        match *budget {
            Budget::Steps(left) | Budget::Evaluations(left) => u64::from(left) >= proposals,
            Budget::WorkUnits(_) => false,
        }
    }

    /// Runs the sweep of every rung on its own scoped thread and returns the total cost.
    fn sweep_on_threads<Q, R>(
        &mut self,
        states: &mut [P; N],
        proposals: &mut [Q; N],
        rngs: &mut [R; N],
    ) -> Result<Cost, Error>
    where
        Q: HastingsProposal<P> + Send,
        R: Rng + Send,
    {
        let sweep = self.sweep;
        let mut replicas = states.each_mut().map(Some);
        let lanes = self
            .rungs
            .iter_mut()
            .zip(&mut self.trackers)
            .zip(self.replica_at.iter().zip(&self.ladder));

        thread::scope(|scope| {
            let mut handles: [Option<ScopedJoinHandle<'_, Result<Cost, Error>>>; N] =
                [const { None }; N];
            let workers = lanes.zip(proposals.iter_mut().zip(rngs.iter_mut()));

            for (handle, (((book, tracker), (&replica, &temperature)), (proposal, rng))) in
                handles.iter_mut().zip(workers)
            {
                let Some(state) = replicas.get_mut(replica).and_then(Option::take) else {
                    continue;
                };

                *handle = Some(scope.spawn(move || {
                    let mut lane = Lane {
                        state,
                        book,
                        tracker,
                        temperature,
                    };

                    lane.finish_sweep(proposal, rng, sweep)
                }));
            }

            collect_in_rung_order(handles)
        })
    }
}

/// Joins the workers in rung order and adds up their costs.
///
/// Returns the error of the lowest failing rung, after all workers have finished.
fn collect_in_rung_order<const N: usize>(
    handles: [Option<ScopedJoinHandle<'_, Result<Cost, Error>>>; N],
) -> Result<Cost, Error> {
    let mut total = Ok(Cost::ZERO);

    for handle in handles.into_iter().flatten() {
        let outcome = match handle.join() {
            Ok(outcome) => outcome,
            Err(payload) => std::panic::resume_unwind(payload),
        };

        total = match (total, outcome) {
            (Ok(sum), Ok(cost)) => Ok(sum.saturating_add(cost)),
            (Ok(_), Err(error)) | (Err(error), _) => Err(error),
        };
    }

    total
}
