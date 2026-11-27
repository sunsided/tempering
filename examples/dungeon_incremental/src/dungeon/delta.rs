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

/// The energy change of one move together with the number of energy terms it took.
///
/// The count is a by-product of the evaluation: every mask whose members are visited is
/// counted where it is used, so nothing is queried a second time to price a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Scored {
    /// Energy after the move minus energy before it.
    pub(crate) delta: i32,
    /// Number of energy terms visited: candidate pairs, corridors and, for a reshape, the
    /// boundary term. A role swap leaves every rectangle where it is and has no boundary
    /// term.
    ///
    /// The flood fill behind the unreachable-rooms term is not counted. It only runs when a
    /// corridor crosses the length limit, which is rare, and then costs a bounded pass over
    /// the corridors.
    pub(crate) terms: u32,
}

impl Dungeon {
    /// Returns the energy change of giving `room` the rectangle `rect`, without applying it.
    ///
    /// The terms visited are the candidate pairs near the old and the new rectangle, the
    /// room's own corridors and its boundary term.
    pub(crate) fn reshape_delta(&self, room: usize, rect: Rect) -> Scored {
        let old = self.rooms[room];
        let new = Room { rect, ..old };
        let (pairs, pair_terms) = self.pair_delta(room, &old, &new);
        let corridors = self.corridors.incident(room);

        let delta = pairs
            + BOUNDARY_WEIGHT * (rect.outside_cells() - old.rect.outside_cells())
            + CORRIDOR_WEIGHT * self.corridor_delta(corridors, room, &old.rect, &rect)
            + UNREACHABLE_WEIGHT * self.unreachable_delta(self.usable_after(room, &rect));

        Scored {
            delta,
            terms: pair_terms + corridors.count_ones() + 1,
        }
    }

    /// Returns the energy change of exchanging the roles of rooms `a` and `b`, without
    /// applying it.
    ///
    /// The set of rectangles on the map stays as it is, so overlap and boundary terms cannot
    /// change. What changes is which role sits where: the thematic cost towards the
    /// neighbors of both rooms, the lengths of the corridors of both roles and, through
    /// them, reachability. The pair `a`, `b` itself keeps its cost because affinity and
    /// distance are symmetric.
    ///
    /// The terms visited are the neighbor candidates of both rooms and the corridors of both
    /// roles.
    pub(crate) fn swap_delta(&self, a: usize, b: usize) -> Scored {
        let (first, second) = (self.rooms[a], self.rooms[b]);
        let pair = 1 << a | 1 << b;
        let (thematic_a, near_a) = self.role_change_delta(&first, &second, pair);
        let (thematic_b, near_b) = self.role_change_delta(&second, &first, pair);
        let corridors = self.corridors.incident(a) | self.corridors.incident(b);

        let delta = THEME_WEIGHT * (thematic_a + thematic_b)
            + CORRIDOR_WEIGHT * self.corridor_delta_of_swap(corridors, a, b)
            + UNREACHABLE_WEIGHT * self.unreachable_delta(self.usable_after_swap(a, b));

        Scored {
            delta,
            terms: near_a + near_b + corridors.count_ones(),
        }
    }

    /// Returns the set of rooms that may be near the rectangle `old` or the rectangle `new`.
    fn candidates(&self, old: &Rect, new: &Rect) -> u32 {
        self.buckets.query(old, QUERY_MARGIN) | self.buckets.query(new, QUERY_MARGIN)
    }

    /// Returns the change of all pair terms (overlap and thematic) when room `index` turns
    /// from `old` into `new`, with the number of candidate pairs visited.
    fn pair_delta(&self, index: usize, old: &Room, new: &Room) -> (i32, u32) {
        let candidates = self.candidates(&old.rect, &new.rect) & !(1 << index);
        let delta = Bits::of_rooms(candidates)
            .map(|other| &self.rooms[other])
            .map(|other| new.pair_cost(other) - old.pair_cost(other))
            .sum();

        (delta, candidates.count_ones())
    }

    /// Returns the change of the summed lengths of `corridors`, the corridors of `room`,
    /// when `room` moves from `old` to `new`.
    fn corridor_delta(&self, corridors: u64, room: usize, old: &Rect, new: &Rect) -> i32 {
        Bits::of(corridors)
            .map(|corridor| &self.rooms[self.corridors.other_end(corridor, room)].rect)
            .map(|other| new.gap(other) - old.gap(other))
            .sum()
    }

    /// Returns the change of the summed lengths of `corridors`, the corridors of `a` and
    /// `b`, if the two rooms trade roles.
    fn corridor_delta_of_swap(&self, corridors: u64, a: usize, b: usize) -> i32 {
        Bits::of(corridors)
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
    /// of `partner`, ignoring the rooms in `excluded`, with the number of neighbor
    /// candidates visited.
    fn role_change_delta(&self, room: &Room, partner: &Room, excluded: u32) -> (i32, u32) {
        let renamed = Room {
            role: partner.role,
            ..*room
        };
        let candidates = self.buckets.query(&room.rect, QUERY_MARGIN) & !excluded;
        let delta = Bits::of_rooms(candidates)
            .map(|other| &self.rooms[other])
            .map(|other| renamed.neighbor_affinity(other) - room.neighbor_affinity(other))
            .sum();

        (delta, candidates.count_ones())
    }
}
