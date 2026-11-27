//! The full-energy oracle: the objective recomputed from the rooms alone.
//!
//! Nothing in this module reads a cache. It looks at all 496 pairs of rooms, measures every
//! corridor and finds the reachable rooms with its own fixed-point iteration. That makes it
//! slow and independent, which is exactly what a reference for the delta code has to be.

use super::Dungeon;
use crate::ROOMS;
use crate::corridors::CORRIDORS;
use crate::energy::{Breakdown, MAX_CORRIDOR};
use crate::role::Role;

impl Dungeon {
    /// Recomputes the total energy from scratch.
    ///
    /// Equivalent to [`breakdown`](Self::breakdown) followed by [`Breakdown::total`].
    #[must_use]
    pub fn full_energy(&self) -> i32 {
        self.breakdown().total()
    }

    /// Recomputes every energy term from scratch, without touching any cache.
    #[must_use]
    pub fn breakdown(&self) -> Breakdown {
        let mut breakdown = Breakdown::default();

        for (index, room) in self.rooms.iter().enumerate() {
            breakdown.boundary_cells += room.rect.outside_cells();

            for other in &self.rooms[index + 1..] {
                breakdown.overlap_cells += room.rect.overlap_cells(&other.rect);
                breakdown.thematic += room.neighbor_affinity(other);
            }
        }

        breakdown.corridor_cells = (0..CORRIDORS).map(|c| self.corridor_length(c)).sum();
        breakdown.unreachable_rooms = self.count_unreachable_from_scratch();

        breakdown
    }

    /// Counts the rooms that cannot be walked to from the entrance.
    ///
    /// Finds the entrance by its role and grows the reached set by sweeping over all
    /// corridors until a sweep adds nothing. Deliberately shares no code with
    /// [`Corridors::reachable_from`](crate::corridors::Corridors::reachable_from).
    fn count_unreachable_from_scratch(&self) -> i32 {
        let mut reached = [false; ROOMS];

        for (flag, room) in reached.iter_mut().zip(&self.rooms) {
            *flag = room.role == Role::Entrance;
        }

        while self.sweep_corridors(&mut reached) {}

        let unreachable = reached.iter().filter(|&&flag| !flag).count();

        i32::try_from(unreachable).expect("at most ROOMS rooms")
    }

    /// Marks rooms next to a reached room over a buildable corridor; returns `true` if any
    /// room was newly marked.
    fn sweep_corridors(&self, reached: &mut [bool; ROOMS]) -> bool {
        let mut grew = false;

        for corridor in 0..CORRIDORS {
            let (from, to) = self.corridors.ends(corridor);
            let buildable = self.corridor_length(corridor) <= MAX_CORRIDOR;

            if buildable && reached[from] != reached[to] {
                reached[from] = true;
                reached[to] = true;
                grew = true;
            }
        }

        grew
    }
}
