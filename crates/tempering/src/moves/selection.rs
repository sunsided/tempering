//! Choosing *which* items take part, and in what order: an active prefix of a pool.
//!
//! The items are split into an ordered active prefix `items[..active]` and a pool
//! `items[active..]` of unused ones. Orienteering, a playlist of encounters, the rooms a
//! level actually uses: every problem that both selects and orders fits this shape.

use crate::{Proposal, TransactionalProblem};
use rand_core::Rng;

use crate::moves::index::{below, coin};

/// A problem whose items are an ordered active prefix followed by a pool of unused ones.
pub trait Selection {
    /// Returns the total number of items, active and pooled.
    fn sequence_len(&self) -> usize;

    /// Returns the number of active items, at most [`sequence_len`](Self::sequence_len).
    fn active_len(&self) -> usize;
}

/// Adds a pooled item to the active prefix, or returns an active one to the pool.
///
/// Both kinds shift the items between the two positions by one, so the relative order of
/// all other items, active and pooled, is kept. Each kind is the inverse of the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Membership {
    /// Moves the pooled item at `from` (at least the active length) to position `at` (at
    /// most the active length) and grows the active prefix by one.
    Insert {
        /// Position of the pooled item.
        from: usize,
        /// Position it takes in the active prefix.
        at: usize,
    },
    /// Moves the active item at `at` to position `to` (at least the active length minus
    /// one) and shrinks the active prefix by one.
    Remove {
        /// Position of the active item.
        at: usize,
        /// Position it takes in the pool, counted after the prefix has shrunk.
        to: usize,
    },
    /// Changes nothing. Proposed when the drawn kind is impossible.
    Stay,
}

impl Membership {
    /// Applies the move to `items` and the active length.
    ///
    /// # Panics
    ///
    /// Panics if a position lies outside `items`, or if the move does not fit `active`: an
    /// insertion from inside the prefix, a removal from the pool.
    pub fn apply<T>(&self, items: &mut [T], active: &mut usize) {
        match *self {
            Self::Insert { from, at } => {
                assert!(
                    at <= *active && from >= *active,
                    "insertion must take from the pool"
                );
                items[at..=from].rotate_right(1);
                *active += 1;
            }
            Self::Remove { at, to } => {
                assert!(
                    at < *active && to + 1 >= *active,
                    "removal must take from the prefix"
                );
                items[at..=to].rotate_left(1);
                *active -= 1;
            }
            Self::Stay => {}
        }
    }

    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        match *self {
            Self::Insert { from, at } => Self::Remove { at, to: from },
            Self::Remove { at, to } => Self::Insert { from: to, at },
            Self::Stay => Self::Stay,
        }
    }
}

/// Proposes an insertion or a removal with probability one half each.
///
/// An insertion takes a uniformly chosen pooled item to a uniformly chosen position of
/// the prefix, including its end; a removal returns a uniformly chosen active item to a
/// uniformly chosen position of the pool. The two choice counts of an insertion are the
/// two choice counts of the removal that undoes it, so the kernel is symmetric. If the
/// drawn kind is impossible (empty pool, empty prefix), the proposal is
/// [`Membership::Stay`].
///
/// Draws three words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct InsertRemove;

impl<P> Proposal<P> for InsertRemove
where
    P: Selection + TransactionalProblem + ?Sized,
    P::Move: From<Membership>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let len = problem.sequence_len();
        let active = problem.active_len();
        let pool = len - active;
        let insert = coin(rng);

        if insert {
            let from = active + below(rng, pool);
            let at = below(rng, active + 1);
            let mv = if pool == 0 {
                Membership::Stay
            } else {
                Membership::Insert { from, at }
            };

            return mv.into();
        }

        let at = below(rng, active);
        let to = active.saturating_sub(1) + below(rng, pool + 1);
        let mv = if active == 0 {
            Membership::Stay
        } else {
            Membership::Remove { at, to }
        };

        mv.into()
    }
}
