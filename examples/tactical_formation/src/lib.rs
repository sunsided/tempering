//! Example: placing a squad of twelve units on a battlefield by simulated annealing.
//!
//! The battlefield is a tile map with walls and four enemy positions. Two fields are
//! precomputed per tile once: the **threat** (enemies within range that can see the tile)
//! and the **cover** (a wall next to the tile). Line of sight to the enemies is
//! precomputed as well. The squad (two snipers, one medic, nine riflemen) then
//! takes positions in continuous coordinates, and the objective weighs
//!
//! - exposure: threat, halved behind cover, doubled for the medic,
//! - engagement: every shooter must see at least one enemy; snipers prefer distance,
//! - spacing: no two units within two tiles of each other,
//! - cohesion: the squad stays together, the medic near its centre,
//! - walls: no unit inside one.
//!
//! The moves come from `temper_san::moves`: [`Nudges`](temper_san::moves::Nudges) perturbs one
//! coordinate by a Gaussian step that shrinks with the temperature and reflects at the
//! map edges, and [`Swaps`](temper_san::moves::Swaps) exchanges the positions of two units,
//! which moves roles instead of bodies. Evaluating a nudge visits the moved unit's
//! fields, its eleven pairs and the squad's running sums: about fifteen terms instead
//! of the eighty of a full evaluation.
//!
//! The library is `no_std` and allocation-free; the `std` feature adds the demo.

#![no_std]
#![forbid(unsafe_code)]

mod battlefield;
mod formation;

pub use battlefield::{Battlefield, ENEMIES, HEIGHT, LAYOUT, WIDTH};
pub use formation::{Formation, FormationMove, Report, UNITS, Unit};
