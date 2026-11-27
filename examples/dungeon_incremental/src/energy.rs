//! The objective: its weights, its term formulas and a per-term breakdown.
//!
//! Every term is an integer, so sums of deltas never drift from a full recomputation and the
//! two can be compared for equality.

use crate::geometry::Rect;
use crate::role::Role;

/// Two rooms whose footprints are at most this many cells apart count as neighbors for the
/// thematic term.
pub const NEAR: i32 = 4;

/// A corridor can be built if its two rooms are at most this many cells apart.
pub const MAX_CORRIDOR: i32 = 10;

/// Cost per cell that two footprints share.
pub const OVERLAP_WEIGHT: i32 = 8;

/// Cost per footprint cell outside the grid.
pub const BOUNDARY_WEIGHT: i32 = 8;

/// Cost per cell of distance between the two rooms of a corridor.
pub const CORRIDOR_WEIGHT: i32 = 2;

/// Cost per room that cannot be walked to from the entrance.
pub const UNREACHABLE_WEIGHT: i32 = 100;

/// Factor on [`Role::affinity`] for every pair of neighboring rooms.
pub const THEME_WEIGHT: i32 = 4;

/// One room: where it is and what it is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Room {
    /// Position and floor size.
    pub rect: Rect,
    /// What the room is used for.
    pub role: Role,
}

impl Room {
    /// Returns the cost of all terms that the pair `self`, `other` contributes on its own:
    /// the weighted overlap, plus the weighted role affinity if the two are neighbors.
    #[must_use]
    pub fn pair_cost(&self, other: &Self) -> i32 {
        OVERLAP_WEIGHT * self.rect.overlap_cells(&other.rect)
            + THEME_WEIGHT * self.neighbor_affinity(other)
    }

    /// Returns the role affinity of the pair if the rooms are within [`NEAR`], else zero.
    #[must_use]
    pub fn neighbor_affinity(&self, other: &Self) -> i32 {
        if self.rect.gap(&other.rect) <= NEAR {
            self.role.affinity(other.role)
        } else {
            0
        }
    }
}

/// The energy of a layout, split by term and before weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Breakdown {
    /// Cells shared by footprints, summed over all pairs of rooms.
    pub overlap_cells: i32,
    /// Footprint cells outside the grid, summed over all rooms.
    pub boundary_cells: i32,
    /// Distance between the two rooms of a corridor, summed over all corridors.
    pub corridor_cells: i32,
    /// Rooms that cannot be walked to from the entrance.
    pub unreachable_rooms: i32,
    /// [`Role::affinity`] summed over all pairs of neighboring rooms. May be negative.
    pub thematic: i32,
}

impl Breakdown {
    /// Returns the weighted sum of all terms: the energy the annealer minimizes.
    #[must_use]
    pub const fn total(&self) -> i32 {
        OVERLAP_WEIGHT * self.overlap_cells
            + BOUNDARY_WEIGHT * self.boundary_cells
            + CORRIDOR_WEIGHT * self.corridor_cells
            + UNREACHABLE_WEIGHT * self.unreachable_rooms
            + THEME_WEIGHT * self.thematic
    }

    /// Returns `true` if the layout can be built: no overlap, nothing outside the grid and
    /// every room reachable from the entrance.
    ///
    /// The corridor and thematic terms are preferences and do not affect validity.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.overlap_cells == 0 && self.boundary_cells == 0 && self.unreachable_rooms == 0
    }
}
