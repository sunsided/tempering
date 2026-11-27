//! The three moves of the example and how the dungeon answers the annealer.

use rand_core::Rng;
use temper_san::{Evaluation, Proposal, ReversibleProblem, Snapshot};

use crate::ROOMS;
use crate::dungeon::Dungeon;
use crate::energy::Room;
use crate::geometry::Rect;

/// Largest distance a single translation moves a room along one axis, in cells.
pub const MAX_SHIFT: i8 = 8;

/// [`ROOMS`] in the type of the room indices inside a [`Move`].
const ROOM_IDS: u8 = 32;

const _: () = assert!(ROOM_IDS as usize == ROOMS);

/// One local change to the dungeon.
///
/// Room indices are below [`ROOMS`]. A move is three bytes, so drawing and discarding one
/// per proposal costs nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Move {
    /// Shift one room by `(dx, dy)` cells.
    Translate {
        /// The room to shift.
        room: u8,
        /// Cells to the right; negative for left.
        dx: i8,
        /// Cells down; negative for up.
        dy: i8,
    },
    /// Turn one room by a quarter around its top-left cell, exchanging width and height.
    Rotate {
        /// The room to turn.
        room: u8,
    },
    /// Exchange the roles of two rooms; both keep their position and size.
    ///
    /// A role includes the corridors that lead to it, see [`Dungeon`].
    SwapRoles {
        /// One room of the pair.
        a: u8,
        /// The other room of the pair. Different from `a`.
        b: u8,
    },
}

/// A move with its target resolved against a concrete dungeon.
///
/// Doubles as the undo token: applying the change that restores the previous rectangle, or
/// swapping the same pair once more, reverts a move. Caches are functions of the rooms
/// alone, so restoring the rooms restores everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Give `room` the rectangle `rect`.
    Reshape {
        /// The room that changes.
        room: usize,
        /// Its rectangle after the change.
        rect: Rect,
    },
    /// Exchange the roles of rooms `a` and `b`.
    Swap {
        /// One room of the pair.
        a: usize,
        /// The other room of the pair.
        b: usize,
    },
}

impl Dungeon {
    /// Resolves `mv` into the concrete change it makes to this dungeon.
    fn change(&self, mv: Move) -> Change {
        match mv {
            Move::Translate { room, dx, dy } => {
                let room = usize::from(room);
                let rect = self.rooms()[room].rect;

                Change::Reshape {
                    room,
                    rect: rect.translated(i32::from(dx), i32::from(dy)),
                }
            }
            Move::Rotate { room } => {
                let room = usize::from(room);

                Change::Reshape {
                    room,
                    rect: self.rooms()[room].rect.rotated(),
                }
            }
            Move::SwapRoles { a, b } => Change::Swap {
                a: usize::from(a),
                b: usize::from(b),
            },
        }
    }

    /// Makes the move `mv` and returns the change that reverts it.
    ///
    /// This is [`ReversibleProblem::apply`] without the energy bookkeeping of the annealer:
    /// the dungeon keeps no running total, so it has no use for the delta.
    pub fn perform(&mut self, mv: &Move) -> Change {
        match self.change(*mv) {
            Change::Reshape { room, rect } => {
                let before = self.rooms()[room].rect;
                self.set_rect(room, rect);

                Change::Reshape { room, rect: before }
            }
            Change::Swap { a, b } => {
                self.swap_roles(a, b);

                Change::Swap { a, b }
            }
        }
    }

    /// Reverts the most recent [`perform`](Self::perform) that returned `change`.
    pub fn revert(&mut self, change: Change) {
        match change {
            Change::Reshape { room, rect } => self.set_rect(room, rect),
            Change::Swap { a, b } => self.swap_roles(a, b),
        }
    }
}

impl ReversibleProblem for Dungeon {
    type Move = Move;
    type Undo = Change;
    type Energy = f64;

    /// Recomputes the energy with the full oracle.
    ///
    /// The annealer calls this at construction and on resync only. It tracks the running
    /// energy itself, by adding up accepted deltas.
    fn energy(&self) -> f64 {
        f64::from(self.full_energy())
    }

    /// Returns the energy change of `mv` and the number of energy terms it visited.
    fn evaluate(&self, mv: &Move) -> Evaluation<f64> {
        let scored = match self.change(*mv) {
            Change::Reshape { room, rect } => self.reshape_delta(room, rect),
            Change::Swap { a, b } => self.swap_delta(a, b),
        };

        Evaluation::with_work(f64::from(scored.delta), u64::from(scored.terms))
    }

    fn apply(&mut self, mv: &Move, _delta: f64) -> Change {
        self.perform(mv)
    }

    fn undo(&mut self, undo: Change) {
        self.revert(undo);
    }
}

impl Snapshot for Dungeon {
    type Snapshot = [Room; ROOMS];

    fn snapshot_into(&self, out: &mut [Room; ROOMS]) {
        *out = *self.rooms();
    }

    fn restore_from(&mut self, snapshot: &[Room; ROOMS]) {
        self.set_rooms(snapshot);
    }
}

/// The move generator of the example: mostly translations, some rotations and role swaps.
///
/// Out of 16 proposals, 12 translate a room, 2 rotate one and 2 swap the roles of a pair.
/// The kernel is symmetric: every move has an inverse that is proposed with the same
/// probability from the state it leads to.
///
/// A translation may draw `(0, 0)`. That is a harmless no-op with a delta of zero;
/// filtering it would cost more than it saves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RoomMoves;

impl RoomMoves {
    /// Draws a room index uniformly. Exact, because [`ROOMS`] is a power of two.
    fn room<R: Rng + ?Sized>(rng: &mut R) -> u8 {
        (rng.next_u32() >> 27).to_le_bytes()[0]
    }

    /// Draws a shift in `-MAX_SHIFT..=MAX_SHIFT`.
    ///
    /// The remainder by 17 is biased by less than one part in a hundred million.
    fn shift<R: Rng + ?Sized>(rng: &mut R) -> i8 {
        let span = u32::from(MAX_SHIFT.unsigned_abs()) * 2 + 1;
        let offset = (rng.next_u32() % span).to_le_bytes()[0];

        MAX_SHIFT.wrapping_neg().wrapping_add_unsigned(offset)
    }

    /// Draws a room different from `first`, uniformly among the other rooms.
    fn partner<R: Rng + ?Sized>(first: u8, rng: &mut R) -> u8 {
        let others = u32::from(ROOM_IDS) - 1;
        let step = (rng.next_u32() % others).to_le_bytes()[0] + 1;

        (first + step) % ROOM_IDS
    }
}

impl Proposal<Dungeon> for RoomMoves {
    fn propose<R: Rng + ?Sized>(&mut self, _dungeon: &Dungeon, rng: &mut R) -> Move {
        let kind = rng.next_u32() >> 28;
        let room = Self::room(rng);

        match kind {
            0..12 => Move::Translate {
                room,
                dx: Self::shift(rng),
                dy: Self::shift(rng),
            },
            12..14 => Move::Rotate { room },
            _ => Move::SwapRoles {
                a: room,
                b: Self::partner(room, rng),
            },
        }
    }
}
