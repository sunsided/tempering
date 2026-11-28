//! Tests of the maze example: the imported topology, the move contract, and placements
//! that keep every hard rule.

mod placement;
mod topology;

use amaze::generators::RecursiveBacktracker4;
use maze_zones::{Maze, from_amaze};

/// Columns of the test mazes.
pub const WIDTH: usize = 10;

/// Cells of the test mazes.
pub const CELLS: usize = WIDTH * WIDTH;

/// Generates the test maze of `seed`.
///
/// # Panics
///
/// Panics if `amaze` produces a maze that is not connected.
#[must_use]
pub fn maze(seed: u64) -> Box<Maze<CELLS>> {
    let grid = RecursiveBacktracker4::new_from_seed(seed).generate(WIDTH, WIDTH);

    Box::new(from_amaze(&grid).unwrap())
}
