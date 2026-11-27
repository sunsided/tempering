//! Energy differences of single moves, computed from the caches.
//!
//! This is the hot path of the example. A reshape (translate or rotate) of one room visits
//! the rooms the spatial index reports near its old and new position, its own corridors and
//! its own boundary term. A role swap visits the neighbors and the corridors of both rooms.
//! Reachability is touched only if a corridor crosses the length limit.

use super::Dungeon;
use crate::bits::Bits;
use crate::energy::{
    BOUNDARY_WEIGHT, CORRIDOR_WEIGHT, NEAR, Room, THEME_WEIGHT, UNREACHABLE_WEIGHT,
};
use crate::geometry::Rect;

/// How far around a footprint the spatial index is asked for neighbor candidates.
///
/// Neighbors are at most [`NEAR`] cells away. One more cell is needed because a gap of
/// exactly `NEAR` means the other footprint *starts* `NEAR` cells past the end of this one.
const QUERY_MARGIN: i32 = NEAR + 1;

impl Dungeon {
    /// Returns the energy change of giving `room` the rectangle `rect`, without applying it.
    pub(crate) fn reshape_delta(&self, room: usize, rect: Rect) -> i32 {
        let old = self.rooms[room];
        let new = Room { rect, ..old };

        self.pair_delta(room, &old, &new)
            + BOUNDARY_WEIGHT * (rect.outside_cells() - old.rect.outside_cells())
            + CORRIDOR_WEIGHT * self.corridor_delta(room, &old.rect, &rect)
            + UNREACHABLE_WEIGHT * self.unreachable_delta(self.usable_after(room, &rect))
    }

    /// Returns the energy change of exchanging the roles of rooms `a` and `b`, without
    /// applying it.
    ///
    /// The set of rectangles on the map stays as it is, so overlap and boundary terms cannot
    /// change. What changes is which role sits where: the thematic cost towards the
    /// neighbors of both rooms, the lengths of the corridors of both roles and, through
    /// them, reachability. The pair `a`, `b` itself keeps its cost because affinity and
    /// distance are symmetric.
    pub(crate) fn swap_delta(&self, a: usize, b: usize) -> i32 {
        let (first, second) = (self.rooms[a], self.rooms[b]);
        let pair = 1 << a | 1 << b;

        let thematic = self.role_change_delta(&first, &second, pair)
            + self.role_change_delta(&second, &first, pair);

        THEME_WEIGHT * thematic
            + CORRIDOR_WEIGHT * self.corridor_delta_of_swap(a, b)
            + UNREACHABLE_WEIGHT * self.unreachable_delta(self.usable_after_swap(a, b))
    }

    /// Returns the number of energy terms [`reshape_delta`](Self::reshape_delta) visits for
    /// this move: candidate pairs, own corridors and the boundary term.
    pub(crate) fn reshape_terms(&self, room: usize, rect: &Rect) -> u32 {
        let candidates = self.candidates(&self.rooms[room].rect, rect) & !(1 << room);

        candidates.count_ones() + self.corridors.incident(room).count_ones() + 1
    }

    /// Returns the number of energy terms [`swap_delta`](Self::swap_delta) visits for this
    /// move: the neighbor candidates of both rooms and the corridors of both roles.
    pub(crate) fn swap_terms(&self, a: usize, b: usize) -> u32 {
        let pair = 1 << a | 1 << b;
        let near_a = self.buckets.query(&self.rooms[a].rect, QUERY_MARGIN) & !pair;
        let near_b = self.buckets.query(&self.rooms[b].rect, QUERY_MARGIN) & !pair;

        let corridors = self.corridors.incident(a) | self.corridors.incident(b);

        near_a.count_ones() + near_b.count_ones() + corridors.count_ones()
    }

    /// Returns the set of rooms that may be near the rectangle `old` or the rectangle `new`.
    fn candidates(&self, old: &Rect, new: &Rect) -> u32 {
        self.buckets.query(old, QUERY_MARGIN) | self.buckets.query(new, QUERY_MARGIN)
    }

    /// Returns the change of all pair terms (overlap and thematic) when room `index` turns
    /// from `old` into `new`.
    fn pair_delta(&self, index: usize, old: &Room, new: &Room) -> i32 {
        let candidates = self.candidates(&old.rect, &new.rect) & !(1 << index);

        Bits::of_rooms(candidates)
            .map(|other| &self.rooms[other])
            .map(|other| new.pair_cost(other) - old.pair_cost(other))
            .sum()
    }

    /// Returns the change of the summed corridor lengths when `room` moves from `old` to
    /// `new`.
    fn corridor_delta(&self, room: usize, old: &Rect, new: &Rect) -> i32 {
        Bits::of(self.corridors.incident(room))
            .map(|corridor| &self.rooms[self.corridors.other_end(corridor, room)].rect)
            .map(|other| new.gap(other) - old.gap(other))
            .sum()
    }

    /// Returns the change of the summed corridor lengths if `a` and `b` trade roles.
    fn corridor_delta_of_swap(&self, a: usize, b: usize) -> i32 {
        Bits::of(self.corridors.incident(a) | self.corridors.incident(b))
            .map(|c| self.corridor_length_if_swapped(c, a, b) - self.corridor_length(c))
            .sum()
    }

    /// Returns the change in the number of unreachable rooms if the usable corridor set
    /// becomes `usable`.
    ///
    /// Zero without a flood fill unless a corridor crossed the length limit.
    fn unreachable_delta(&self, usable: u64) -> i32 {
        if usable == self.usable {
            return 0;
        }

        let reachable = self.corridors.reachable_from(self.entrance, usable);
        let before = self.reachable.count_ones();
        let after = reachable.count_ones();

        i32::try_from(before).expect("at most 32 bits")
            - i32::try_from(after).expect("at most 32 bits")
    }

    /// Returns the change of the summed neighbor affinities of `room` if it takes the role
    /// of `partner`, ignoring the rooms in `excluded`.
    fn role_change_delta(&self, room: &Room, partner: &Room, excluded: u32) -> i32 {
        let renamed = Room {
            role: partner.role,
            ..*room
        };
        let candidates = self.buckets.query(&room.rect, QUERY_MARGIN) & !excluded;

        Bits::of_rooms(candidates)
            .map(|other| &self.rooms[other])
            .map(|other| renamed.neighbor_affinity(other) - room.neighbor_affinity(other))
            .sum()
    }
}
