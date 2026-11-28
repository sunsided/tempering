//! The adjacencies a sequence move changes, and the incremental path cost built on them.

use core::ops::{Add, Sub};

use super::SequenceMove;

/// Whether the last item of a sequence is linked back to the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Closure {
    /// An open path: `len - 1` links, the ends have one neighbour each.
    Open,
    /// A closed tour: `len` links, the last item precedes the first.
    Closed,
}

/// A directed adjacency between the items at two positions: `from` directly before `to`.
pub type Link = (usize, usize);

/// The links a sequence move breaks and the links it creates.
///
/// At most four of each. Positions refer to the sequence before the move, so the value
/// of a link is read from the unchanged items, which is what lets a problem score a move
/// before applying it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Links {
    /// Links that exist before the move and not after; the first `removed_len` are valid.
    removed: [Link; 4],
    /// Number of valid entries in `removed`.
    removed_len: usize,
    /// Links that exist after the move and not before; the first `added_len` are valid.
    added: [Link; 4],
    /// Number of valid entries in `added`.
    added_len: usize,
}

impl Links {
    /// No links changed.
    pub const EMPTY: Self = Self {
        removed: [(0, 0); 4],
        removed_len: 0,
        added: [(0, 0); 4],
        added_len: 0,
    };

    /// Returns the links the move breaks.
    #[must_use]
    pub fn removed(&self) -> &[Link] {
        &self.removed[..self.removed_len]
    }

    /// Returns the links the move creates.
    #[must_use]
    pub fn added(&self) -> &[Link] {
        &self.added[..self.added_len]
    }

    /// Records a broken link, unless one of its ends lies beyond the end of an open path.
    pub(crate) fn remove(&mut self, from: Option<usize>, to: Option<usize>) {
        if let (Some(from), Some(to)) = (from, to) {
            self.removed[self.removed_len] = (from, to);
            self.removed_len += 1;
        }
    }

    /// Records a created link, unless one of its ends lies beyond the end of an open path.
    pub(crate) fn add(&mut self, from: Option<usize>, to: Option<usize>) {
        if let (Some(from), Some(to)) = (from, to) {
            self.added[self.added_len] = (from, to);
            self.added_len += 1;
        }
    }
}

/// The neighbourhood arithmetic of a sequence: who precedes and who follows a position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ends {
    /// Number of items.
    len: usize,
    /// Whether the last item links back to the first.
    closure: Closure,
}

impl Ends {
    /// Creates the arithmetic for `len` items.
    pub(crate) const fn new(len: usize, closure: Closure) -> Self {
        Self { len, closure }
    }

    /// Returns the position before `position`, if there is one.
    pub(crate) const fn prev(self, position: usize) -> Option<usize> {
        match self.closure {
            Closure::Open => position.checked_sub(1),
            Closure::Closed if position == 0 => Some(self.len - 1),
            Closure::Closed => Some(position - 1),
        }
    }

    /// Returns the position after `position`, if there is one.
    pub(crate) const fn next(self, position: usize) -> Option<usize> {
        match self.closure {
            Closure::Open if position + 1 < self.len => Some(position + 1),
            Closure::Open => None,
            Closure::Closed if position + 1 == self.len => Some(0),
            Closure::Closed => Some(position + 1),
        }
    }

    /// Returns `true` for a closed tour of exactly `span` items.
    ///
    /// Rearranging a whole tour by a rotation or a reversal leaves its set of links as it
    /// was (for reversal, up to direction).
    pub(crate) const fn is_cycle_of(self, span: usize) -> bool {
        matches!(self.closure, Closure::Closed) && span >= self.len
    }
}

/// Returns the change of `Σ cost(a, b)` over all links `(a, b)` of `items` that `mv` would
/// cause, without applying it.
///
/// Visits at most eight links, whatever the length of the sequence. `cost` is called with
/// the item before and the item after each link. For a [`Reverse`](crate::moves::Reverse) the
/// result is exact only if `cost(a, b) == cost(b, a)`; the other moves keep the direction
/// of every link they do not change.
///
/// `E::default()` must be zero, as it is for the primitive numbers.
///
/// # Panics
///
/// Panics if `mv` refers to a position outside `items`.
pub fn path_delta<M, T, E, F>(mv: &M, items: &[T], closure: Closure, mut cost: F) -> E
where
    M: SequenceMove,
    E: Copy + Default + Add<Output = E> + Sub<Output = E>,
    F: FnMut(&T, &T) -> E,
{
    let links = mv.links(items.len(), closure);
    let mut sum = |set: &[Link]| {
        set.iter().fold(E::default(), |total, &(a, b)| {
            total + cost(&items[a], &items[b])
        })
    };

    let added = sum(links.added());

    added - sum(links.removed())
}
