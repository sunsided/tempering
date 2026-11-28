//! Uniform generators of the four sequence moves.

use crate::{Error, Proposal, TransactionalProblem};
use rand_core::Rng;

use super::{Relocate, Reverse, Rotate, Sequence, Swap};
use crate::moves::index::{below, distinct_pair};

/// Proposes to exchange two distinct, uniformly chosen positions.
///
/// Draws two words. On a sequence of fewer than two items it proposes the no-op swap of
/// position zero with itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Swaps;

impl<P> Proposal<P> for Swaps
where
    P: Sequence + TransactionalProblem + ?Sized,
    P::Move: From<Swap>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let (first, second) = distinct_pair(rng, problem.sequence_len());

        Swap::new(first, second).into()
    }
}

/// Proposes to move a uniformly chosen item to a uniformly chosen other position.
///
/// Draws two words. On a sequence of fewer than two items it proposes the no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Relocations;

impl<P> Proposal<P> for Relocations
where
    P: Sequence + TransactionalProblem + ?Sized,
    P::Move: From<Relocate>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let len = problem.sequence_len();
        let from = below(rng, len);
        let offset = 1 + below(rng, len.saturating_sub(1));
        let to = if len < 2 { from } else { (from + offset) % len };

        Relocate { from, to }.into()
    }
}

/// Proposes to reverse the segment between two distinct, uniformly chosen positions: 2-opt.
///
/// Draws two words. On a sequence of fewer than two items it proposes the no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Reversals;

impl<P> Proposal<P> for Reversals
where
    P: Sequence + TransactionalProblem + ?Sized,
    P::Move: From<Reverse>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let (first, last) = distinct_pair(rng, problem.sequence_len());

        Reverse::new(first, last).into()
    }
}

/// Proposes to exchange two adjacent segments of bounded length: or-opt.
///
/// Both segment lengths are drawn uniformly from `1..=m`, where `m` is the bound given
/// at construction, capped at half the sequence length, and the start uniformly from the
/// positions where both fit. Drawing both lengths from the same range is what makes the
/// kernel symmetric: the inverse of a rotation is the rotation with the two lengths
/// exchanged. With a bound of three this is the classical or-opt neighbourhood.
///
/// Draws three words. On a sequence of fewer than two items it proposes the no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rotations {
    /// Longest segment either side of the exchange may have. At least one.
    max_part: usize,
}

impl Rotations {
    /// Creates the generator with segments of at most `max_part` items.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `max_part` is zero.
    pub const fn new(max_part: usize) -> Result<Self, Error> {
        if max_part == 0 {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { max_part })
    }

    /// Creates the generator without a bound below half the sequence length.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_part: usize::MAX,
        }
    }

    /// Returns the longest segment a proposal may move.
    #[must_use]
    pub const fn max_part(&self) -> usize {
        self.max_part
    }
}

impl<P> Proposal<P> for Rotations
where
    P: Sequence + TransactionalProblem + ?Sized,
    P::Move: From<Rotate>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let len = problem.sequence_len();
        let bound = self.max_part.min(len / 2);
        let first = 1 + below(rng, bound);
        let second = 1 + below(rng, bound);
        let start = below(rng, (len + 1).saturating_sub(first + second));

        if bound == 0 {
            return Rotate {
                start: 0,
                end: 0,
                by: 0,
            }
            .into();
        }

        Rotate {
            start,
            end: start + first + second,
            by: first,
        }
        .into()
    }
}
