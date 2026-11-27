//! The largest few edge coordinates, for an O(1) bounding box under local changes.

use crate::RECTS;
use crate::grid::{Mask, bit};

/// How many of the largest values are remembered: one more than a move can change.
const KEPT: usize = 3;

const _: () = assert!(
    RECTS >= KEPT,
    "the tracker needs at least as many rectangles as slots"
);

/// One remembered edge: its coordinate and the rectangle it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Edge {
    /// The edge coordinate in pixels.
    value: u32,
    /// Index of the rectangle that owns the edge.
    rect: usize,
}

/// The three largest edge coordinates over all rectangles, with their owners.
///
/// The bounding box of the layout is a maximum over all rectangles, which a single move could
/// otherwise only re-evaluate in O(n). A move changes at most two rectangles, so the maximum
/// over the *other* rectangles is always among the three largest remembered here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extremes {
    /// The largest edges, sorted descending by value.
    top: [Edge; KEPT],
}

impl Extremes {
    /// Collects the largest edges from one coordinate per rectangle, in O(n).
    pub fn of(values: impl IntoIterator<Item = u32>) -> Self {
        let mut top = [Edge { value: 0, rect: 0 }; KEPT];

        for (rect, value) in values.into_iter().enumerate() {
            insert_sorted(&mut top, Edge { value, rect }, rect);
        }

        Self { top }
    }

    /// Returns the largest edge among the rectangles that are *not* in `excluded`.
    ///
    /// `excluded` may hold at most two rectangles.
    pub fn max_excluding(&self, excluded: Mask) -> u32 {
        debug_assert!(
            excluded.count_ones() < 3,
            "a move changes at most two rectangles"
        );

        self.top
            .iter()
            .find(|edge| excluded & bit(edge.rect) == 0)
            .map_or(0, |edge| edge.value)
    }

    /// Returns `true` if giving `rect` the edge `value` could change the remembered set.
    ///
    /// That is the case if `rect` is one of the remembered owners, or `value` reaches the
    /// smallest remembered edge. Otherwise the tracker is still exact after the change.
    pub fn is_affected_by(&self, rect: usize, value: u32) -> bool {
        value >= self.top[KEPT - 1].value || self.top.iter().any(|edge| edge.rect == rect)
    }
}

/// Inserts `edge` into the descending `top` list if it is among the first `seen + 1` largest.
///
/// `seen` is the number of edges offered before; slots at or beyond it are still unused.
fn insert_sorted(top: &mut [Edge; KEPT], edge: Edge, seen: usize) {
    let used = seen.min(KEPT);
    let position = top[..used]
        .iter()
        .position(|kept| edge.value > kept.value)
        .unwrap_or(used);

    if position < KEPT {
        top.copy_within(position..KEPT - 1, position + 1);
        top[position] = edge;
    }
}
