//! The fixed corridor graph: which rooms must be connected to which.

use rand_core::Rng;

use crate::ROOMS;
use crate::bits::Bits;

/// Number of corridors: a spanning tree over all rooms plus [`LOOPS`] extra connections.
pub const CORRIDORS: usize = ROOMS - 1 + LOOPS;

/// Number of corridors added on top of the spanning tree, so the dungeon has cycles.
const LOOPS: usize = 5;

/// How far back in room order a room may look for its parent in the spanning tree.
///
/// Small values give long, winding dungeons; large values give hubs with many doors.
const PARENT_WINDOW: u32 = 3;

/// Distance in room order that every loop corridor bridges.
///
/// Larger than [`PARENT_WINDOW`], so a loop never duplicates a tree corridor.
const LOOP_SPAN: u8 = 7;

/// The topology of the dungeon: an undirected graph over room indices.
///
/// The graph is created once and never changes; annealing only decides where the rooms go.
/// Whether a corridor can actually be built depends on the distance between its two rooms
/// and is tracked by the dungeon, not here.
///
/// Corridor sets are `u64` masks with bit `c` standing for corridor `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corridors {
    /// The two rooms each corridor connects. Never equal.
    ends: [(u8, u8); CORRIDORS],
    /// For every room, the set of corridors that end in it.
    incident: [u64; ROOMS],
}

impl Corridors {
    /// Draws a corridor graph: a random spanning tree with a few fixed loops.
    ///
    /// Room `i > 0` is connected to one of the up to [`PARENT_WINDOW`] rooms before it, which
    /// makes the graph connected by construction.
    #[must_use]
    pub fn generate<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let mut ends = [(0, 0); CORRIDORS];
        let (tree, loops) = ends.split_at_mut(ROOMS - 1);

        for (child, slot) in (1_u8..).zip(tree) {
            let window = u32::from(child).min(PARENT_WINDOW);
            let back = (rng.next_u32() % window).to_le_bytes()[0];
            *slot = (child - 1 - back, child);
        }

        for (start, slot) in (0_u8..).step_by(usize::from(LOOP_SPAN) - 1).zip(loops) {
            *slot = (start, start + LOOP_SPAN);
        }

        Self::from_ends(ends)
    }

    /// Builds the graph, including the per-room incidence sets, from corridor end points.
    ///
    /// # Panics
    ///
    /// Panics if a corridor names a room index of [`ROOMS`] or more.
    #[must_use]
    pub fn from_ends(ends: [(u8, u8); CORRIDORS]) -> Self {
        let mut incident = [0; ROOMS];

        for (corridor, &(from, to)) in ends.iter().enumerate() {
            incident[usize::from(from)] |= 1 << corridor;
            incident[usize::from(to)] |= 1 << corridor;
        }

        Self { ends, incident }
    }

    /// Returns the two rooms that `corridor` connects.
    #[must_use]
    pub fn ends(&self, corridor: usize) -> (usize, usize) {
        let (from, to) = self.ends[corridor];

        (usize::from(from), usize::from(to))
    }

    /// Returns the room at the far end of `corridor`, seen from `room`.
    #[must_use]
    pub fn other_end(&self, corridor: usize, room: usize) -> usize {
        let (from, to) = self.ends(corridor);

        if from == room { to } else { from }
    }

    /// Returns the set of corridors that end in `room`.
    #[must_use]
    pub const fn incident(&self, room: usize) -> u64 {
        self.incident[room]
    }

    /// Returns the set of rooms that can be walked to from `start` over `usable` corridors.
    ///
    /// A flood fill over bit masks: every room enters the frontier at most once and every
    /// corridor is looked at from both of its ends, so the cost is bounded by twice
    /// [`CORRIDORS`]. The result always contains `start`.
    #[must_use]
    pub fn reachable_from(&self, start: usize, usable: u64) -> u32 {
        let mut reached = 1_u32 << start;
        let mut frontier = reached;

        while frontier != 0 {
            let room = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;

            for corridor in Bits::of(self.incident[room] & usable) {
                let neighbor = 1_u32 << self.other_end(corridor, room);
                frontier |= neighbor & !reached;
                reached |= neighbor;
            }
        }

        reached
    }
}

#[cfg(test)]
mod tests {
    use super::{CORRIDORS, Corridors};
    use crate::ROOMS;
    use crate::rng::SplitMix64;

    /// With every corridor usable, the spanning tree reaches all rooms from anywhere.
    #[test]
    fn generated_graph_is_connected() {
        for seed in 0..32 {
            let corridors = Corridors::generate(&mut SplitMix64::new(seed));

            assert_eq!(corridors.reachable_from(0, u64::MAX), u32::MAX, "{seed}");
            assert_eq!(corridors.reachable_from(ROOMS - 1, u64::MAX), u32::MAX);
        }
    }

    /// No corridor connects a room to itself and no two corridors connect the same pair.
    #[test]
    fn generated_graph_has_no_self_loops_or_duplicates() {
        let corridors = Corridors::generate(&mut SplitMix64::new(7));

        for first in 0..CORRIDORS {
            let (from, to) = corridors.ends(first);
            assert_ne!(from, to);

            for second in first + 1..CORRIDORS {
                assert_ne!(corridors.ends(second), (from, to));
            }
        }
    }

    /// Without usable corridors only the start is reached; a chain is followed to its end.
    #[test]
    fn flood_fill_follows_usable_corridors_only() {
        let corridors = Corridors::generate(&mut SplitMix64::new(7));
        let first_two = corridors.incident(0) & corridors.incident(1);

        assert_eq!(corridors.reachable_from(5, 0), 1 << 5);
        assert_eq!(corridors.reachable_from(0, first_two), 0b11);
    }
}
