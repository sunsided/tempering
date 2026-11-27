//! The full-energy oracle against layouts small enough to evaluate by hand.
//!
//! The oracle is the reference for everything incremental, so it gets its own reference:
//! numbers worked out on paper.

use dungeon_incremental::{Breakdown, CORRIDORS, Corridors, Dungeon, ROOMS, Rect, Role, Room};

/// Distance between the top-left cells of neighboring rooms in [`lattice`], in cells.
const PITCH: i32 = 16;

/// Floor side length of every room in [`lattice`], in cells.
const SIDE: i32 = 5;

/// Returns a chain `0 - 1 - ... - 31` plus the loops `(0, 7)`, `(6, 13)`, `(12, 19)`,
/// `(18, 25)` and `(24, 31)`.
fn chain_with_loops() -> Corridors {
    let mut ends = [(0, 0); CORRIDORS];
    let (chain, loops) = ends.split_at_mut(ROOMS - 1);

    for (room, slot) in (1_u8..).zip(chain) {
        *slot = (room - 1, room);
    }

    for (start, slot) in (0_u8..).step_by(6).zip(loops) {
        *slot = (start, start + 7);
    }

    Corridors::from_ends(ends)
}

/// Returns 32 rooms of 5 by 5 cells in four rows of eight, 16 cells apart, in room order.
///
/// Room 0 is the entrance, room 1 the boss, all others are cells. Horizontal neighbors are
/// exactly 10 cells apart: far enough to not be thematic neighbors, close enough for a
/// corridor.
fn lattice() -> [Room; ROOMS] {
    let mut index = 0;

    [(); ROOMS].map(|()| {
        let (column, row) = (index % 8, index / 8);
        let role = match index {
            0 => Role::Entrance,
            1 => Role::Boss,
            _ => Role::Cell,
        };
        index += 1;

        Room {
            rect: Rect::new(column * PITCH, row * PITCH, SIDE, SIDE),
            role,
        }
    })
}

/// In the lattice only corridors within a row can be built, so only the first row is
/// reachable.
///
/// Corridor lengths: 28 chain links within rows of 10 cells, 3 row wraps of 106 + 10, the
/// two loops within a row of 106, and three diagonal loops of 10 + 10.
#[test]
fn lattice_matches_the_hand_computed_energy() {
    let dungeon = Dungeon::from_parts(lattice(), chain_with_loops());
    let expected = Breakdown {
        overlap_cells: 0,
        boundary_cells: 0,
        corridor_cells: 28 * 10 + 3 * 116 + 2 * 106 + 3 * 20,
        unreachable_rooms: 24,
        thematic: 0,
    };

    assert_eq!(dungeon.breakdown(), expected);
    assert_eq!(dungeon.full_energy(), 2 * 900 + 100 * 24);
    assert_eq!(dungeon.reachable_rooms(), 0xFF);
    assert!(!expected.is_valid());
}

/// Pushing the boss onto the entrance and the last room over the border shows up in every
/// term.
///
/// The boss at `(2, 0)` shares 4 by 6 footprint cells with the entrance, which also makes
/// the two thematic neighbors (affinity 6) and cuts the boss off from room 2 (24 cells).
/// The last room at `(125, 48)` has 3 by 6 footprint cells outside the grid.
#[test]
fn overlap_boundary_and_theme_are_counted() {
    let mut rooms = lattice();
    rooms[1].rect = Rect::new(2, 0, SIDE, SIDE);
    rooms[31].rect = Rect::new(125, 48, SIDE, SIDE);

    let dungeon = Dungeon::from_parts(rooms, chain_with_loops());
    let expected = Breakdown {
        overlap_cells: 24,
        boundary_cells: 18,
        corridor_cells: 900 - 10 + 14 + 13 + 13,
        unreachable_rooms: 30,
        thematic: 6,
    };

    assert_eq!(dungeon.breakdown(), expected);
    assert_eq!(dungeon.reachable_rooms(), 0b11);
}

/// A layout without overlap, inside the grid and fully connected is valid, whatever its
/// corridor and thematic terms say.
#[test]
fn validity_ignores_the_preference_terms() {
    let valid = Breakdown {
        corridor_cells: 500,
        thematic: 40,
        ..Breakdown::default()
    };
    let unreachable = Breakdown {
        unreachable_rooms: 1,
        ..valid
    };

    assert!(valid.is_valid());
    assert!(!unreachable.is_valid());
}
