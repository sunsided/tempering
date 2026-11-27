//! The dungeon state and the caches that make moves cheap to evaluate.

mod delta;
mod oracle;

use rand_core::Rng;

use crate::ROOMS;
use crate::bits::Bits;
use crate::buckets::Buckets;
use crate::corridors::{CORRIDORS, Corridors};
use crate::energy::{MAX_CORRIDOR, Room};
use crate::geometry::{GRID, Rect};
use crate::role::Role;

/// Smallest floor side length a generated room can have, in cells.
const MIN_SIDE: u32 = 5;

/// Number of different floor side lengths; sides range up to `MIN_SIDE + SIDE_CHOICES - 1`.
const SIDE_CHOICES: u32 = 10;

/// The role of every room, by room index.
///
/// One entrance, one boss, two treasuries, two shrines, three libraries, three armories, six
/// barracks and fourteen cells. Positions are random, so the order here carries no meaning.
#[rustfmt::skip]
const ROLES: [Role; ROOMS] = [
    Role::Entrance, Role::Boss, Role::Treasury, Role::Treasury,
    Role::Shrine, Role::Shrine, Role::Library, Role::Library,
    Role::Library, Role::Armory, Role::Armory, Role::Armory,
    Role::Barracks, Role::Barracks, Role::Barracks, Role::Barracks,
    Role::Barracks, Role::Barracks, Role::Cell, Role::Cell,
    Role::Cell, Role::Cell, Role::Cell, Role::Cell,
    Role::Cell, Role::Cell, Role::Cell, Role::Cell,
    Role::Cell, Role::Cell, Role::Cell, Role::Cell,
];

/// 32 rectangular rooms on a 128 by 128 grid, connected by a fixed corridor graph.
///
/// The rooms are the state. Everything else is a cache derived from them, kept up to date by
/// every change so that the energy *difference* of a move can be computed from the handful
/// of rooms and corridors the move touches:
///
/// - [`Buckets`]: which rooms are near a given rectangle. Overlap and thematic adjacency are
///   pair terms, and only pairs that share a bucket neighborhood can contribute.
/// - the set of *usable* corridors, those short enough to be built. A move changes it only
///   if one of the moved room's own corridors crosses the length limit.
/// - the set of rooms reachable from the entrance. It is recomputed only when the usable set
///   changes.
///
/// The type is `Copy` and holds no pointers: about 1.2 kB of plain data, no heap.
/// Two dungeons compare equal only if rooms *and* all caches are equal, which is what the
/// exact-undo contract of the annealer asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dungeon {
    /// The rooms, by room index.
    rooms: [Room; ROOMS],
    /// The fixed corridor graph.
    corridors: Corridors,
    /// Cache: spatial index over the footprints of [`rooms`](Self::rooms).
    buckets: Buckets,
    /// Cache: the corridors whose rooms are at most [`MAX_CORRIDOR`] apart.
    usable: u64,
    /// Cache: the rooms that can be walked to from the entrance over usable corridors.
    reachable: u32,
    /// Index of the room with [`Role::Entrance`]. Fixed: roles stay with their index.
    entrance: usize,
}

impl Dungeon {
    /// Scatters rooms of random size uniformly over the grid and draws a corridor graph.
    ///
    /// The result is a bad layout on purpose: rooms overlap and most corridors are too long.
    /// Every room starts inside the grid.
    #[must_use]
    pub fn generate<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let corridors = Corridors::generate(rng);
        let rooms = ROLES.map(|role| Room {
            rect: random_rect(rng),
            role,
        });

        Self::from_parts(rooms, corridors)
    }

    /// Builds a dungeon, including all caches, from rooms and a corridor graph.
    ///
    /// # Panics
    ///
    /// Panics unless exactly one room has [`Role::Entrance`].
    #[must_use]
    pub fn from_parts(rooms: [Room; ROOMS], corridors: Corridors) -> Self {
        let entrances = rooms.iter().filter(|room| room.role == Role::Entrance);
        assert_eq!(
            entrances.count(),
            1,
            "exactly one room must be the entrance"
        );

        let mut dungeon = Self {
            rooms,
            corridors,
            buckets: Buckets::new(),
            usable: 0,
            reachable: 0,
            entrance: 0,
        };
        dungeon.rebuild_caches();

        dungeon
    }

    /// Returns all rooms, by room index.
    #[must_use]
    pub const fn rooms(&self) -> &[Room; ROOMS] {
        &self.rooms
    }

    /// Returns the corridor graph.
    #[must_use]
    pub const fn corridors(&self) -> &Corridors {
        &self.corridors
    }

    /// Returns the index of the entrance room.
    #[must_use]
    pub const fn entrance(&self) -> usize {
        self.entrance
    }

    /// Returns the set of corridors that are short enough to be built, as a bit mask.
    #[must_use]
    pub const fn usable_corridors(&self) -> u64 {
        self.usable
    }

    /// Returns the set of rooms reachable from the entrance, as a bit mask.
    #[must_use]
    pub const fn reachable_rooms(&self) -> u32 {
        self.reachable
    }

    /// Replaces all rooms and rebuilds every cache from them.
    ///
    /// # Panics
    ///
    /// Panics if `rooms` assigns the roles differently than the current rooms do.
    pub fn set_rooms(&mut self, rooms: &[Room; ROOMS]) {
        let same_roles = self
            .rooms
            .iter()
            .zip(rooms)
            .all(|(old, new)| old.role == new.role);
        assert!(same_roles, "roles are fixed per room index");

        self.rooms = *rooms;
        self.rebuild_caches();
    }

    /// Returns `true` if every cache equals what a rebuild from the rooms alone produces.
    ///
    /// Costs a full rebuild. Meant for tests and debug assertions.
    #[must_use]
    pub fn caches_are_consistent(&self) -> bool {
        *self == Self::from_parts(self.rooms, self.corridors)
    }

    /// Moves or reshapes `room` to `rect` and updates all caches.
    pub(crate) fn set_rect(&mut self, room: usize, rect: Rect) {
        self.buckets.remove(room, &self.rooms[room].rect);
        self.buckets.insert(room, &rect);
        self.rooms[room].rect = rect;

        let usable = self.usable_after(room, &rect);
        self.set_usable(usable);
    }

    /// Exchanges the roles of rooms `a` and `b` and updates all caches.
    ///
    /// A role is a node of the corridor graph: it carries the [`Role`] and the corridors
    /// that belong to it. Room indices identify roles, so the exchange is carried out by
    /// letting the two indices trade rectangles. On the map, two rooms stay where they are
    /// and trade what they are and where their doors lead.
    pub(crate) fn swap_roles(&mut self, a: usize, b: usize) {
        let (rect_a, rect_b) = (self.rooms[a].rect, self.rooms[b].rect);
        let usable = self.usable_after_swap(a, b);

        self.buckets.remove(a, &rect_a);
        self.buckets.remove(b, &rect_b);
        self.buckets.insert(a, &rect_b);
        self.buckets.insert(b, &rect_a);
        self.rooms[a].rect = rect_b;
        self.rooms[b].rect = rect_a;

        self.set_usable(usable);
    }

    /// Stores a new usable corridor set and, if it differs, refreshes the reachable rooms.
    fn set_usable(&mut self, usable: u64) {
        if usable == self.usable {
            return;
        }

        self.usable = usable;
        self.reachable = self.corridors.reachable_from(self.entrance, usable);
    }

    /// Returns the usable corridor set as it would be with `room` at `rect`.
    ///
    /// Only the corridors that end in `room` can change, so only those are measured.
    fn usable_after(&self, room: usize, rect: &Rect) -> u64 {
        let mut usable = self.usable;

        for corridor in Bits::of(self.corridors.incident(room)) {
            let other = self.corridors.other_end(corridor, room);
            let length = rect.gap(&self.rooms[other].rect);
            usable = with_corridor(usable, corridor, length);
        }

        usable
    }

    /// Returns the usable corridor set as it would be after `a` and `b` traded roles.
    ///
    /// Only the corridors that end in `a` or `b` can change.
    fn usable_after_swap(&self, a: usize, b: usize) -> u64 {
        let mut usable = self.usable;

        for corridor in Bits::of(self.corridors.incident(a) | self.corridors.incident(b)) {
            let length = self.corridor_length_if_swapped(corridor, a, b);
            usable = with_corridor(usable, corridor, length);
        }

        usable
    }

    /// Returns the length `corridor` would have after `a` and `b` traded roles.
    fn corridor_length_if_swapped(&self, corridor: usize, a: usize, b: usize) -> i32 {
        let (from, to) = self.corridors.ends(corridor);

        self.rect_if_swapped(from, a, b)
            .gap(self.rect_if_swapped(to, a, b))
    }

    /// Returns the rectangle `room` would have after `a` and `b` traded roles.
    const fn rect_if_swapped(&self, room: usize, a: usize, b: usize) -> &Rect {
        if room == a {
            &self.rooms[b].rect
        } else if room == b {
            &self.rooms[a].rect
        } else {
            &self.rooms[room].rect
        }
    }

    /// Recomputes every cache from the rooms and the corridor graph.
    fn rebuild_caches(&mut self) {
        self.buckets = Buckets::new();

        for (index, room) in self.rooms.iter().enumerate() {
            self.buckets.insert(index, &room.rect);

            if room.role == Role::Entrance {
                self.entrance = index;
            }
        }

        self.usable = (0..CORRIDORS)
            .filter(|&corridor| self.corridor_length(corridor) <= MAX_CORRIDOR)
            .fold(0, |usable, corridor| usable | 1 << corridor);
        self.reachable = self.corridors.reachable_from(self.entrance, self.usable);
    }

    /// Returns the distance between the two rooms of `corridor`, in cells.
    fn corridor_length(&self, corridor: usize) -> i32 {
        let (from, to) = self.corridors.ends(corridor);

        self.rooms[from].rect.gap(&self.rooms[to].rect)
    }
}

/// Returns `usable` with the bit of `corridor` set according to its `length`.
const fn with_corridor(usable: u64, corridor: usize, length: i32) -> u64 {
    let bit = 1 << corridor;

    if length <= MAX_CORRIDOR {
        usable | bit
    } else {
        usable & !bit
    }
}

/// Draws a room rectangle of random size that lies inside the grid.
fn random_rect<R: Rng + ?Sized>(rng: &mut R) -> Rect {
    let w = random_below(rng, SIDE_CHOICES) + cell(MIN_SIDE);
    let h = random_below(rng, SIDE_CHOICES) + cell(MIN_SIDE);
    let x = random_below(rng, GRID.unsigned_abs() - w.unsigned_abs());
    let y = random_below(rng, GRID.unsigned_abs() - h.unsigned_abs());

    Rect::new(x, y, w, h)
}

/// Draws a cell count in `0..bound`.
///
/// Uses a plain remainder. For the bounds used here (below 128) the bias towards small
/// values is under one part in ten million.
fn random_below<R: Rng + ?Sized>(rng: &mut R, bound: u32) -> i32 {
    cell(rng.next_u32() % bound)
}

/// Converts a small unsigned cell count to the signed coordinate type.
fn cell(count: u32) -> i32 {
    i32::try_from(count).expect("cell counts are far below i32::MAX")
}
