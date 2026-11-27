//! Building a [`Maze`] from an `amaze` wall grid.

use amaze::preamble::{Direction4, GridCoord2D, Wall4Grid};
use temper_san::Error;

use crate::{Direction, Maze};

/// Returns the `amaze` direction that matches `direction`.
const fn wall(direction: Direction) -> Direction4 {
    match direction {
        Direction::North => Direction4::NORTH,
        Direction::East => Direction4::EAST,
        Direction::South => Direction4::SOUTH,
        Direction::West => Direction4::WEST,
    }
}

/// Converts an `amaze` maze of `N` cells into a [`Maze`].
///
/// A cell is open towards every direction in which it has no wall and a neighbour.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if the grid does not have `N` cells, or what
/// [`Maze::new`] reports for a grid that is not connected.
pub fn from_amaze<const N: usize>(grid: &Wall4Grid) -> Result<Maze<N>, Error> {
    let width = grid.width();

    if width * grid.height() != N {
        return Err(Error::InvalidParameter);
    }

    let exits = core::array::from_fn(|cell| {
        let coords = GridCoord2D::new(cell % width, cell / width);
        let walls = grid.get(coords).copied().unwrap_or(Direction4::ALL);

        Direction::ALL
            .iter()
            .filter(|&&direction| {
                !walls.contains(wall(direction)) && is_inside(grid, coords, direction)
            })
            .fold(0, |mask, direction| mask | direction.bit())
    });

    Maze::new(width, exits)
}

/// Returns `true` if the cell next to `coords` towards `direction` is on the grid.
fn is_inside(grid: &Wall4Grid, coords: GridCoord2D, direction: Direction) -> bool {
    match direction {
        Direction::North => coords.y > 0,
        Direction::South => coords.y + 1 < grid.height(),
        Direction::West => coords.x > 0,
        Direction::East => coords.x + 1 < grid.width(),
    }
}
