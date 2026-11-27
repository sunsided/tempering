//! Incremental evaluation: what a set of placement changes does to each energy term.

use super::Atlas;
use crate::grid::{Mask, bit, members};
use crate::moves::Changes;
use crate::terms::difference;
use crate::{Footprint, Placement, TermsDelta};

impl Atlas {
    /// Returns the change of each energy term if `changes` were applied, and how many
    /// energy terms that took.
    ///
    /// Visits the grid neighbors of the changed rectangles and nothing else:
    /// O(k) for k neighbors, independent of the number of rectangles.
    ///
    /// Counted as terms are the pairwise overlaps before and after, two overflows per
    /// changed rectangle, the overlap of two changed rectangles with each other, and the
    /// bounding box. A move that changes nothing still costs the bounding-box term. The
    /// count falls out of the evaluation: no grid cell is queried a second time for it.
    pub(super) fn delta_of(&self, changes: &Changes) -> (TermsDelta, u64) {
        let moved = moved_mask(changes);
        let mut visited = 1 + u64::from(pair_terms(changes));
        let mut delta = TermsDelta {
            bounding_area: self.bounding_area_delta(changes, moved),
            ..TermsDelta::default()
        };

        for &(rect, to) in changes.as_slice() {
            let before = self.footprint(rect);
            let after = to.footprint(self.sizes[rect]);
            let (overlap_before, neighbors_before) = self.overlap_with_others(before, moved);
            let (overlap_after, neighbors_after) = self.overlap_with_others(after, moved);

            delta.overflow += difference(after.overflow(), before.overflow());
            delta.overlap += difference(overlap_after, overlap_before);
            visited += u64::from(neighbors_before + neighbors_after) + 2;
        }

        delta.overlap += self.mutual_overlap_delta(changes);

        (delta, visited)
    }

    /// Returns the unchanged rectangles that share a grid cell with `footprint`.
    fn neighbors(&self, footprint: Footprint, moved: Mask) -> Mask {
        self.grid.candidates(footprint) & !moved
    }

    /// Sums the area `footprint` shares with every rectangle that is not in `moved`, and
    /// returns it with the number of rectangles that were looked at.
    fn overlap_with_others(&self, footprint: Footprint, moved: Mask) -> (u64, u32) {
        let neighbors = self.neighbors(footprint, moved);
        let overlap = members(neighbors)
            .map(|other| footprint.overlap(self.footprint(other)))
            .sum();

        (overlap, neighbors.count_ones())
    }

    /// Returns the change of the area two changed rectangles share with each other.
    ///
    /// Zero unless `changes` holds two rectangles; a swap of equally sized rectangles is the
    /// typical case where this term matters.
    fn mutual_overlap_delta(&self, changes: &Changes) -> i64 {
        let &[(first, first_to), (second, second_to)] = changes.as_slice() else {
            return 0;
        };

        let before = self.footprint(first).overlap(self.footprint(second));
        let after = self
            .footprint_at(first, first_to)
            .overlap(self.footprint_at(second, second_to));

        difference(after, before)
    }

    /// Returns the change of the bounding area, from the edge trackers, in O(1).
    fn bounding_area_delta(&self, changes: &Changes, moved: Mask) -> i64 {
        let mut right = self.rights.max_excluding(moved);
        let mut bottom = self.bottoms.max_excluding(moved);

        for &(rect, to) in changes.as_slice() {
            let after = self.footprint_at(rect, to);
            right = right.max(after.right);
            bottom = bottom.max(after.bottom);
        }

        let before = self.rights.max_excluding(0) * self.bottoms.max_excluding(0);

        difference(u64::from(right) * u64::from(bottom), u64::from(before))
    }

    /// Returns the pixels `rect` would cover at `placement`.
    const fn footprint_at(&self, rect: usize, placement: Placement) -> Footprint {
        placement.footprint(self.sizes[rect])
    }
}

/// Returns the set of rectangles that `changes` gives a new placement.
fn moved_mask(changes: &Changes) -> Mask {
    changes
        .as_slice()
        .iter()
        .fold(0, |mask, &(rect, _)| mask | bit(rect))
}

/// Returns the number of mutual-overlap terms of `changes`: two for a pair, none otherwise.
fn pair_terms(changes: &Changes) -> u8 {
    if changes.as_slice().len() == 2 { 2 } else { 0 }
}
