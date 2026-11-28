//! Example: annealing where the zones of a level go, on the topology of a maze.
//!
//! A perfect maze from [`amaze`](https://crates.io/crates/amaze) decides which cells are
//! connected. Ten zones are then placed on its cells by simulated annealing: an entrance,
//! an exit, a key, the door it opens, three treasures and three monster spawners. The
//! objective reads only path distances through the maze, which are precomputed once, so a
//! move costs a few table lookups whatever the size of the maze:
//!
//! - the exit is far from the entrance,
//! - the door lies on the one path from entrance to exit, and the key is reachable without
//!   passing through it, on a side branch rather than on the main path,
//! - treasures sit in dead ends, spread out,
//! - spawners keep away from the entrance and from each other and guard the treasures.
//!
//! The moves come from `temper_san::moves`: a [`Swaps`](temper_san::moves::Swaps) of two zones,
//! mixed with [`Places`], which moves one zone to any cell. The zones form a
//! [`Sequence`](temper_san::moves::Sequence) of cells, so the library's swap applies directly.
//! A `TabuSearch` from `temper_san::methods` over the same moves serves as a second
//! solver.
//!
//! The library is `no_std` and allocation-free; the `std` feature adds the import from
//! `amaze` and the command-line demo.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "std")]
mod import;
mod maze;
mod moves;
mod zones;

#[cfg(feature = "std")]
pub use import::from_amaze;
pub use maze::{Direction, Maze};
pub use moves::{Places, ZoneMove};
pub use zones::{Report, Role, ZONES, Zones};
