//! The unchecked form in which a [`ParallelTempering`] run is read from a checkpoint.

use serde::Deserialize;

use super::ParallelTempering;
use super::lane::{ProposedFor, RungBook};
use crate::proposal::{LogProbabilityOf, TemperatureOf};
use crate::{Error, SwapStats, TransactionalProblem};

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
    /// Returns `true` if the fields satisfy the invariants the run relies on.
    ///
    /// The sweep is not zero, no rung has done more than a sweep in the current round, and
    /// `replica_at` is a permutation of `0..N`, so indexing the caller's states with it
    /// cannot go out of bounds or visit a replica twice.
    fn is_valid(&self) -> bool {
        let rounds_ok = self.rungs.iter().all(|rung| rung.done <= self.sweep);

        self.sweep != 0 && rounds_ok && is_permutation(&self.replica_at)
    }
}

impl<P: TransactionalProblem, const N: usize, B> TryFrom<ParallelTemperingParts<P, N, B>>
    for ParallelTempering<P, N, B>
{
    type Error = Error;

    fn try_from(parts: ParallelTemperingParts<P, N, B>) -> Result<Self, Error> {
        if !parts.is_valid() {
            return Err(Error::InvalidParameter);
        }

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
    use super::is_permutation;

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
