//! Full evaluation of the energy from the placements alone.

use super::Atlas;
use crate::{RECTS, Terms};

/// Number of energy terms a full evaluation visits: all pairs, all overflows, one box.
pub const FULL_EVALUATION_TERMS: u64 = (RECTS * (RECTS - 1) / 2 + RECTS + 1) as u64;

impl Atlas {
    /// Recomputes every energy term from scratch, in O(n^2).
    ///
    /// This is the oracle the incremental evaluation is tested against. It reads the sizes
    /// and placements only and shares no code path with the grid or the edge trackers, so a
    /// bug in the caches cannot hide in both.
    #[must_use]
    pub fn terms(&self) -> Terms {
        Terms {
            overlap: self.pairwise_overlap(),
            overflow: (0..RECTS).map(|rect| self.footprint(rect).overflow()).sum(),
            bounding_area: self.scanned_bounding_area(),
        }
    }

    /// Sums the shared area over all pairs of rectangles.
    fn pairwise_overlap(&self) -> u64 {
        let mut overlap = 0;

        for first in 0..RECTS {
            let footprint = self.footprint(first);

            for second in first + 1..RECTS {
                overlap += footprint.overlap(self.footprint(second));
            }
        }

        overlap
    }

    /// Computes the area of the origin-anchored bounding box by scanning all rectangles.
    fn scanned_bounding_area(&self) -> u64 {
        let footprints = (0..RECTS).map(|rect| self.footprint(rect));
        let right = footprints.clone().map(|it| it.right).max().unwrap_or(0);
        let bottom = footprints.map(|it| it.bottom).max().unwrap_or(0);

        u64::from(right) * u64::from(bottom)
    }
}
