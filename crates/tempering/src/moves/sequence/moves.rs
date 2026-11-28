//! The four sequence moves and how each one rearranges items and links.

use super::links::Ends;
use super::{Closure, Links, SequenceMove};

/// Exchanges the items at two positions.
///
/// Its own inverse. Equal positions make it a no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swap {
    /// The smaller of the two positions.
    first: usize,
    /// The larger of the two positions; equal to `first` for the no-op.
    second: usize,
}

impl Swap {
    /// Creates the exchange of positions `a` and `b`, in either order.
    #[must_use]
    pub const fn new(a: usize, b: usize) -> Self {
        if a <= b {
            Self {
                first: a,
                second: b,
            }
        } else {
            Self {
                first: b,
                second: a,
            }
        }
    }

    /// Returns the smaller position.
    #[must_use]
    pub const fn first(&self) -> usize {
        self.first
    }

    /// Returns the larger position.
    #[must_use]
    pub const fn second(&self) -> usize {
        self.second
    }

    /// Returns the links of an exchange of two neighbours, `left` directly before `right`.
    fn neighbour_links(left: usize, right: usize, ends: Ends) -> Links {
        let mut links = Links::EMPTY;
        let (before, after) = (ends.prev(left), ends.next(right));

        links.remove(before, Some(left));
        links.remove(Some(left), Some(right));
        links.remove(Some(right), after);
        links.add(before, Some(right));
        links.add(Some(right), Some(left));
        links.add(Some(left), after);

        links
    }

    /// Returns the links of an exchange of two items that are not neighbours.
    fn distant_links(self, ends: Ends) -> Links {
        let mut links = Links::EMPTY;
        let (i, j) = (self.first, self.second);

        links.remove(ends.prev(i), Some(i));
        links.remove(Some(i), ends.next(i));
        links.remove(ends.prev(j), Some(j));
        links.remove(Some(j), ends.next(j));
        links.add(ends.prev(i), Some(j));
        links.add(Some(j), ends.next(i));
        links.add(ends.prev(j), Some(i));
        links.add(Some(i), ends.next(j));

        links
    }
}

impl SequenceMove for Swap {
    fn apply<T>(&self, items: &mut [T]) {
        items.swap(self.first, self.second);
    }

    fn inverse(&self) -> Self {
        *self
    }

    fn links(&self, len: usize, closure: Closure) -> Links {
        let ends = Ends::new(len, closure);
        let (i, j) = (self.first, self.second);

        if i == j || ends.is_cycle_of(2) {
            return Links::EMPTY;
        }

        if j == i + 1 {
            return Self::neighbour_links(i, j, ends);
        }

        if ends.next(j) == Some(i) {
            // The last and the first item of a closed tour are neighbours too.
            return Self::neighbour_links(j, i, ends);
        }

        self.distant_links(ends)
    }
}

/// Moves the item at one position to another, shifting the items in between by one.
///
/// This is the insertion move. Its inverse moves the item back. Equal positions make it a
/// no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Relocate {
    /// Position of the item before the move.
    pub from: usize,
    /// Position of the item after the move.
    pub to: usize,
}

impl Relocate {
    /// Returns the same rearrangement as a rotation of the range between both positions.
    #[must_use]
    pub const fn as_rotation(&self) -> Rotate {
        if self.from <= self.to {
            Rotate {
                start: self.from,
                end: self.to + 1,
                by: 1,
            }
        } else {
            Rotate {
                start: self.to,
                end: self.from + 1,
                by: self.from - self.to,
            }
        }
    }
}

impl SequenceMove for Relocate {
    fn apply<T>(&self, items: &mut [T]) {
        if self.from != self.to {
            self.as_rotation().apply(items);
        }
    }

    fn inverse(&self) -> Self {
        Self {
            from: self.to,
            to: self.from,
        }
    }

    fn links(&self, len: usize, closure: Closure) -> Links {
        if self.from == self.to {
            return Links::EMPTY;
        }

        self.as_rotation().links(len, closure)
    }
}

/// Reverses the segment between two positions, both included: the 2-opt move.
///
/// Its own inverse. Equal positions make it a no-op. For a tour this replaces two links
/// by two others and reverses the direction of travel in between, so [`path_delta`]
/// computes its energy change exactly only for symmetric link costs.
///
/// [`path_delta`]: crate::moves::path_delta
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Reverse {
    /// First position of the segment.
    first: usize,
    /// Last position of the segment, at least `first`.
    last: usize,
}

impl Reverse {
    /// Creates the reversal of the segment between positions `a` and `b`, in either order.
    #[must_use]
    pub const fn new(a: usize, b: usize) -> Self {
        if a <= b {
            Self { first: a, last: b }
        } else {
            Self { first: b, last: a }
        }
    }

    /// Returns the first position of the segment.
    #[must_use]
    pub const fn first(&self) -> usize {
        self.first
    }

    /// Returns the last position of the segment.
    #[must_use]
    pub const fn last(&self) -> usize {
        self.last
    }
}

impl SequenceMove for Reverse {
    fn apply<T>(&self, items: &mut [T]) {
        items[self.first..=self.last].reverse();
    }

    fn inverse(&self) -> Self {
        *self
    }

    fn links(&self, len: usize, closure: Closure) -> Links {
        let ends = Ends::new(len, closure);
        let (i, j) = (self.first, self.last);

        if i == j || ends.is_cycle_of(j - i + 1) {
            return Links::EMPTY;
        }

        let mut links = Links::EMPTY;
        links.remove(ends.prev(i), Some(i));
        links.remove(Some(j), ends.next(j));
        links.add(ends.prev(i), Some(j));
        links.add(Some(i), ends.next(j));

        links
    }
}

/// Exchanges two adjacent segments: `[start, start + by)` and `[start + by, end)`.
///
/// This is the or-opt or segment-insertion move: the first segment travels behind the
/// second. Its inverse rotates the same range by the length of the second segment. A
/// `by` of zero or of the full range length makes it a no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rotate {
    /// First position of the range.
    pub start: usize,
    /// One past the last position of the range.
    pub end: usize,
    /// Length of the first segment, at most `end - start`.
    pub by: usize,
}

impl Rotate {
    /// Returns the number of positions in the range.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the rotation leaves every item where it is.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.by == 0 || self.by >= self.len()
    }
}

impl SequenceMove for Rotate {
    fn apply<T>(&self, items: &mut [T]) {
        items[self.start..self.end].rotate_left(self.by);
    }

    fn inverse(&self) -> Self {
        Self {
            by: self.len() - self.by,
            ..*self
        }
    }

    fn links(&self, len: usize, closure: Closure) -> Links {
        let ends = Ends::new(len, closure);

        if self.is_empty() || ends.is_cycle_of(self.len()) {
            return Links::EMPTY;
        }

        let first_end = self.start + self.by - 1;
        let second_start = self.start + self.by;
        let last = self.end - 1;
        let (before, after) = (ends.prev(self.start), ends.next(last));

        let mut links = Links::EMPTY;
        links.remove(before, Some(self.start));
        links.remove(Some(first_end), Some(second_start));
        links.remove(Some(last), after);
        links.add(before, Some(second_start));
        links.add(Some(last), Some(self.start));
        links.add(Some(first_end), after);

        links
    }
}
