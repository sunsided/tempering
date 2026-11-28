//! The imported maze is a connected tree with symmetric path distances.

use maze_zones::{Direction, Maze};

use crate::{CELLS, WIDTH, maze};

/// A perfect maze has one opening fewer than cells, and distances are symmetric.
#[test]
fn imported_mazes_are_trees() {
    for seed in 0..5 {
        let maze = maze(seed);
        let openings: u32 = (0..CELLS).map(|cell| maze.degree(cell)).sum();

        assert_eq!(openings / 2, u32::try_from(CELLS - 1).unwrap());

        for a in 0..CELLS {
            for b in 0..CELLS {
                assert_eq!(maze.distance(a, b), maze.distance(b, a));
            }
        }
    }
}

/// Every open neighbour is one step away.
#[test]
fn open_neighbours_are_adjacent() {
    let maze = maze(7);

    for cell in 0..CELLS {
        for direction in Direction::ALL {
            if maze.is_open(cell, direction) {
                let next = maze.neighbour(cell, direction).unwrap();
                assert_eq!(maze.distance(cell, next), 1);
            }
        }
    }
}

/// A maze whose openings do not match is refused, and so is a disconnected one.
#[test]
fn inconsistent_mazes_are_refused() {
    let mut exits = [0_u8; 4];
    exits[0] = Direction::East.bit();

    assert!(Maze::<4>::new(2, exits).is_err());
    assert!(Maze::<4>::new(2, [0; 4]).is_err());
    assert!(Maze::<4>::new(3, [0; 4]).is_err());
    assert_eq!(WIDTH * WIDTH, CELLS);
}
