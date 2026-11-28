//! Splitting and merging groups of an ordered partition.
//!
//! An ordered partition of `n` items is a sequence plus `n - 1` boundary slots, one
//! between each pair of neighbours. A set slot ends a group. Vehicle routes in a giant
//! tour, waves of a spawn schedule and squads in a marching order all look like this.
//! Splitting a group sets a slot, merging two neighbouring groups clears it; combined
//! with the sequence moves, items also travel between groups.

use core::ops::Range;

use crate::{Proposal, TransactionalProblem};
use rand_core::Rng;

use crate::moves::index::below;

/// A problem whose groups are delimited by boundary slots.
pub trait Partition {
    /// Returns the number of boundary slots: the number of items minus one.
    fn boundary_slots(&self) -> usize;
}

/// Splits a group at a slot that is clear, or merges two groups at a slot that is set.
///
/// Its own inverse. Whether it splits or merges depends on the state it is applied to,
/// see [`splits`](Self::splits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Toggle {
    /// The boundary slot, between items `slot` and `slot + 1`; `usize::MAX` for the no-op.
    pub slot: usize,
}

impl Toggle {
    /// The move that changes nothing, proposed for a partition without slots.
    pub const NONE: Self = Self { slot: usize::MAX };

    /// Flips the slot.
    ///
    /// # Panics
    ///
    /// Panics if the slot lies outside `cuts`, unless this is [`Toggle::NONE`].
    pub fn apply(&self, cuts: &mut [bool]) {
        if *self != Self::NONE {
            cuts[self.slot] = !cuts[self.slot];
        }
    }

    /// Returns `true` if applying the move to `cuts` splits a group, `false` if it merges
    /// two groups or is the no-op.
    ///
    /// # Panics
    ///
    /// Panics if the slot lies outside `cuts`, unless this is [`Toggle::NONE`].
    #[must_use]
    pub fn splits(&self, cuts: &[bool]) -> bool {
        *self != Self::NONE && !cuts[self.slot]
    }

    /// Returns the move that undoes this one: the move itself.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        *self
    }
}

/// Proposes to flip a uniformly chosen boundary slot.
///
/// Draws one word. Without slots it proposes [`Toggle::NONE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SplitMerge;

impl<P> Proposal<P> for SplitMerge
where
    P: Partition + TransactionalProblem + ?Sized,
    P::Move: From<Toggle>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let slots = problem.boundary_slots();
        let slot = below(rng, slots);

        if slots == 0 {
            return Toggle::NONE.into();
        }

        Toggle { slot }.into()
    }
}

/// Returns the item ranges of the groups that `cuts` delimit, in order.
///
/// `cuts` has one entry per boundary slot, so the items are `0..cuts.len() + 1`.
pub fn groups(cuts: &[bool]) -> impl Iterator<Item = Range<usize>> + '_ {
    let ends = cuts
        .iter()
        .enumerate()
        .filter(|&(_, &cut)| cut)
        .map(|(slot, _)| slot + 1)
        .chain(core::iter::once(cuts.len() + 1));

    ends.scan(0, |start, end| {
        let group = *start..end;
        *start = end;

        Some(group)
    })
}

#[cfg(test)]
mod tests {
    use super::{Toggle, groups};

    /// Groups cover every item once, in order, and end where the cuts are.
    #[test]
    fn groups_follow_the_cuts() {
        let cuts = [false, true, false, false, true];
        let mut found = groups(&cuts);

        assert_eq!(found.next(), Some(0..2));
        assert_eq!(found.next(), Some(2..5));
        assert_eq!(found.next(), Some(5..6));
        assert_eq!(found.next(), None);
    }

    /// A toggle splits on a clear slot, merges on a set one, and undoes itself.
    #[test]
    fn toggle_splits_merges_and_undoes() {
        let mut cuts = [false; 3];
        let toggle = Toggle { slot: 1 };

        assert!(toggle.splits(&cuts));
        toggle.apply(&mut cuts);
        assert_eq!(cuts, [false, true, false]);
        assert!(!toggle.splits(&cuts));
        toggle.inverse().apply(&mut cuts);
        assert_eq!(cuts, [false; 3]);
    }
}
