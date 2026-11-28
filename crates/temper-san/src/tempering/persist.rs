//! The unchecked form in which a [`ParallelTempering`] run is read from a checkpoint.

use serde::Deserialize;

use super::ParallelTempering;
use super::lane::{ProposedFor, RungBook};
use crate::proposal::{LogProbabilityOf, TemperatureOf};
use crate::{Energy, Error, SwapStats, TransactionalProblem};

/// The fields of a [`ParallelTempering`] run, not yet validated.
///
/// The field names and order are those of the run, so the serialized forms agree.
#[derive(Deserialize)]
#[serde(
    rename = "ParallelTempering",
    bound(
        deserialize = "B: Deserialize<'de>, TemperatureOf<P>: Deserialize<'de>, \
                       P::Energy: Deserialize<'de>, P::Move: Deserialize<'de>, \
                       LogProbabilityOf<P>: Deserialize<'de>"
    )
)]
pub(super) struct ParallelTemperingParts<P: TransactionalProblem, const N: usize, B> {
    /// The temperature of each rung.
    #[serde(with = "crate::serde_array")]
    ladder: [TemperatureOf<P>; N],
    /// The bookkeeping of each rung.
    #[serde(with = "crate::serde_array")]
    rungs: [RungBook<P::Energy>; N],
    /// The best-state tracker of each rung.
    #[serde(with = "crate::serde_array")]
    trackers: [B; N],
    /// The replica at each rung; checked to be a permutation.
    #[serde(with = "crate::serde_array")]
    replica_at: [usize; N],
    /// Exchange counters per pair of neighboring rungs.
    #[serde(with = "crate::serde_array")]
    swaps: [SwapStats; N],
    /// Proposals per rung and round; checked not to be zero.
    sweep: u32,
    /// Number of completed rounds.
    round: u64,
    /// Number of rounds after which the run is complete.
    round_limit: Option<u64>,
    /// A drawn proposal kept for the next call.
    pending: Option<ProposedFor<P>>,
}

impl<P: TransactionalProblem, const N: usize, B> ParallelTemperingParts<P, N, B> {
    /// Checks what [`ParallelTempering::with_trackers`] checks, plus the bookkeeping.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if there are no rungs, the sweep is zero, a rung has
    ///   done more than a sweep in the current round, `replica_at` is not a permutation
    ///   of `0..N`, or a proposal is pending although every rung has finished the round.
    ///   The permutation check keeps indexing the caller's states in bounds and visits
    ///   every replica once. A pending proposal belongs to the first unfinished rung; with
    ///   none left, the next exchange would move another replica under it.
    ///
    /// Rungs may be out of phase, for example `0` and `sweep` done in the same round:
    /// `ParallelTempering::advance_parallel` leaves a run like that
    /// when a lower rung fails, and the run continues from it correctly.
    /// - The error of [`Energy::check_temperature`] for an invalid rung temperature.
    /// - [`Error::NonFiniteEnergy`] if a rung's current or best energy is NaN.
    fn validate(&self) -> Result<(), Error> {
        let rounds_ok = self.rungs.iter().all(|rung| rung.done <= self.sweep);
        let round_open = self.rungs.iter().any(|rung| rung.done < self.sweep);
        let pending_ok = self.pending.is_none() || round_open;

        if N == 0
            || self.sweep == 0
            || !rounds_ok
            || !pending_ok
            || !is_permutation(&self.replica_at)
        {
            return Err(Error::InvalidParameter);
        }

        self.ladder
            .iter()
            .try_for_each(|&temperature| P::Energy::check_temperature(temperature))?;

        let energy_is_nan =
            |rung: &RungBook<P::Energy>| rung.energy.is_nan() || rung.best_energy.is_nan();

        if self.rungs.iter().any(energy_is_nan) {
            return Err(Error::NonFiniteEnergy);
        }

        Ok(())
    }
}

impl<P: TransactionalProblem, const N: usize, B> TryFrom<ParallelTemperingParts<P, N, B>>
    for ParallelTempering<P, N, B>
{
    type Error = Error;

    fn try_from(parts: ParallelTemperingParts<P, N, B>) -> Result<Self, Error> {
        parts.validate()?;

        Ok(Self {
            ladder: parts.ladder,
            rungs: parts.rungs,
            trackers: parts.trackers,
            replica_at: parts.replica_at,
            swaps: parts.swaps,
            sweep: parts.sweep,
            round: parts.round,
            round_limit: parts.round_limit,
            pending: parts.pending,
        })
    }
}

/// Returns `true` if `indices` holds every value of `0..N` exactly once.
fn is_permutation<const N: usize>(indices: &[usize; N]) -> bool {
    let mut seen = [false; N];

    for &index in indices {
        match seen.get_mut(index) {
            Some(slot) if !*slot => *slot = true,
            _ => return false,
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::{ParallelTemperingParts, RungBook, is_permutation};
    use crate::{Error, Evaluation, Proposed, ReversibleProblem, SwapStats};

    /// Proposals per rung and round in the checkpoints below.
    const SWEEP: u32 = 3;

    /// A position on a line; only its type matters to the validation.
    struct Point(i32);

    impl ReversibleProblem for Point {
        type Move = i32;
        type Undo = i32;
        type Energy = f64;

        fn energy(&self) -> f64 {
            f64::from(self.0)
        }

        fn evaluate(&self, step: &i32) -> Evaluation<f64> {
            Evaluation::new(f64::from(*step))
        }

        fn apply(&mut self, step: &i32, _delta: f64) -> i32 {
            self.0 += step;
            -step
        }

        fn undo(&mut self, step: i32) {
            self.0 += step;
        }
    }

    /// Returns the parts of a two-rung run with the given progress in the current round.
    fn parts(done: [u32; 2], pending: Option<i32>) -> ParallelTemperingParts<Point, 2, ()> {
        let book = |done| RungBook {
            done,
            ..RungBook::new(0.0)
        };

        ParallelTemperingParts {
            ladder: [1.0, 2.0],
            rungs: done.map(book),
            trackers: [(); 2],
            replica_at: [0, 1],
            swaps: [SwapStats::default(); 2],
            sweep: SWEEP,
            round: 5,
            round_limit: None,
            pending: pending.map(Proposed::symmetric),
        }
    }

    /// A proposal may be pending while a rung still owes the round proposals.
    #[test]
    fn a_pending_proposal_of_an_open_round_is_accepted() {
        assert_eq!(parts([SWEEP, 1], Some(1)).validate(), Ok(()));
    }

    /// With every rung finished, no rung is left that a pending proposal could belong to.
    #[test]
    fn a_pending_proposal_of_a_finished_round_is_refused() {
        assert_eq!(
            parts([SWEEP, SWEEP], Some(1)).validate(),
            Err(Error::InvalidParameter)
        );
        assert_eq!(parts([SWEEP, SWEEP], None).validate(), Ok(()));
    }

    /// Rungs out of phase are a state a failed threaded round leaves behind, so they pass.
    #[test]
    fn rungs_out_of_phase_are_accepted() {
        assert_eq!(parts([0, SWEEP], None).validate(), Ok(()));
        assert_eq!(parts([0, SWEEP], Some(1)).validate(), Ok(()));
    }

    /// Every index once, in any order, is a permutation; so is the empty array.
    #[test]
    fn permutations_are_recognized() {
        assert!(is_permutation(&[2, 0, 1]));
        assert!(is_permutation::<0>(&[]));
    }

    /// A repeated index or one outside `0..N` is not.
    #[test]
    fn repeated_or_out_of_range_indices_are_refused() {
        assert!(!is_permutation(&[0, 0, 1]));
        assert!(!is_permutation(&[0, 1, 3]));
    }
}
