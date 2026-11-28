//! Moves on an ordered sequence of items: tours, schedules, build orders, layouts.
//!
//! The four moves are permutations of positions. Each one changes at most three or four
//! adjacencies of the sequence, which is what makes path and tour objectives cheap to
//! evaluate incrementally, see [`path_delta`].

mod generators;
mod links;
mod moves;

pub use generators::{Relocations, Reversals, Rotations, Swaps};
pub use links::{Closure, Link, Links, path_delta};
pub use moves::{Relocate, Reverse, Rotate, Swap};

/// A problem whose state contains one ordered sequence of items.
///
/// The generators of this module read the length from it; the problem owns the items and
/// applies moves to them with [`SequenceMove::apply`].
pub trait Sequence {
    /// Returns the number of items in the sequence.
    ///
    /// The generators assume it stays the same for the whole run.
    fn sequence_len(&self) -> usize;
}

/// A rearrangement of a sequence that can be applied in place and inverted exactly.
pub trait SequenceMove: Copy {
    /// Rearranges `items` in place.
    ///
    /// # Panics
    ///
    /// Panics if the move refers to a position outside `items`.
    fn apply<T>(&self, items: &mut [T]);

    /// Returns the move that undoes this one.
    #[must_use]
    fn inverse(&self) -> Self;

    /// Returns the adjacencies this move breaks and creates in a sequence of `len` items.
    ///
    /// Positions in the result refer to the sequence *before* the move. The sets are exact
    /// for directed adjacencies except for [`Reverse`], which also reverses the direction
    /// of every link inside its segment; for it they are exact only for a symmetric link
    /// cost. A move that changes no link, such as a no-op or a rotation of a whole tour,
    /// returns empty sets.
    #[must_use]
    fn links(&self, len: usize, closure: Closure) -> Links;
}

/// Any one of the four sequence moves, for problems that mix them.
///
/// Every generator of this module produces a move that converts into this enum, so a
/// problem with `type Move = TourMove` accepts all of them and their [`Mix`](crate::moves::Mix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TourMove {
    /// Exchange two items.
    Swap(Swap),
    /// Move one item to another position.
    Relocate(Relocate),
    /// Reverse a segment (2-opt).
    Reverse(Reverse),
    /// Exchange two adjacent segments (or-opt).
    Rotate(Rotate),
}

impl SequenceMove for TourMove {
    fn apply<T>(&self, items: &mut [T]) {
        match self {
            Self::Swap(mv) => mv.apply(items),
            Self::Relocate(mv) => mv.apply(items),
            Self::Reverse(mv) => mv.apply(items),
            Self::Rotate(mv) => mv.apply(items),
        }
    }

    fn inverse(&self) -> Self {
        match self {
            Self::Swap(mv) => Self::Swap(mv.inverse()),
            Self::Relocate(mv) => Self::Relocate(mv.inverse()),
            Self::Reverse(mv) => Self::Reverse(mv.inverse()),
            Self::Rotate(mv) => Self::Rotate(mv.inverse()),
        }
    }

    fn links(&self, len: usize, closure: Closure) -> Links {
        match self {
            Self::Swap(mv) => mv.links(len, closure),
            Self::Relocate(mv) => mv.links(len, closure),
            Self::Reverse(mv) => mv.links(len, closure),
            Self::Rotate(mv) => mv.links(len, closure),
        }
    }
}

impl From<Swap> for TourMove {
    fn from(mv: Swap) -> Self {
        Self::Swap(mv)
    }
}

impl From<Relocate> for TourMove {
    fn from(mv: Relocate) -> Self {
        Self::Relocate(mv)
    }
}

impl From<Reverse> for TourMove {
    fn from(mv: Reverse) -> Self {
        Self::Reverse(mv)
    }
}

impl From<Rotate> for TourMove {
    fn from(mv: Rotate) -> Self {
        Self::Rotate(mv)
    }
}
