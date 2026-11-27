//! Texture atlas packing: 64 rectangles on a fixed 1024 x 1024 atlas, annealed in place.
//!
//! This example shows what `temper-san` is built around: a move touches one or two
//! rectangles, so its effect on the energy is computed from their neighbors alone, the state
//! is changed in place only when the move is accepted, and nothing is ever cloned or
//! allocated.
//!
//! # The problem
//!
//! | | |
//! |---|---|
//! | State | one [`Placement`] (corner and rotation flag) for each of the [`RECTS`] rectangles |
//! | Moves | [`Move::Translate`], [`Move::Rotate`], [`Move::Swap`], proposed by [`Mover`] |
//! | Penalties | overlap between rectangles and overflow past the atlas edge, [`OVERLAP_WEIGHT`] and [`OVERFLOW_WEIGHT`] energy units per square pixel |
//! | Objective | area of the origin-anchored bounding box of all rectangles, one unit per square pixel |
//!
//! The energy is the weighted sum of the three [`Terms`]. All of them are integers, so the
//! `f64` energies are exact, the sum of a million deltas equals a full recomputation bit for
//! bit, and a seed reproduces the same run on every target.
//!
//! # How a proposal is evaluated
//!
//! ```mermaid
//! flowchart LR
//!     M[Move] --> C[Changes: at most two new placements]
//!     C --> G[Grid: OR the cell masks under the old and new footprints]
//!     G --> O[overlap with the k neighbors found]
//!     C --> F[overflow of the old and new footprints]
//!     C --> E[Extremes: largest edge among the unchanged rectangles]
//!     E --> B[bounding area]
//!     O --> D[TermsDelta]
//!     F --> D
//!     B --> D
//! ```
//!
//! - **Overlap, O(k).** A 16 x 16 grid of `u64` bit masks records which rectangles touch
//!   which 64-pixel cell. The neighbors of a footprint are the OR of at most a few masks.
//! - **Overflow, O(1).** A property of the changed rectangles alone.
//! - **Bounding area, O(1).** The box is a maximum over all rectangles. The three largest
//!   right and bottom edges are tracked, and since a move changes at most two rectangles,
//!   the largest edge among the others is always one of them.
//!
//! On the benchmark run a proposal visits 11 energy terms on average. A full evaluation
//! visits [`FULL_EVALUATION_TERMS`] = 2081: all 2016 pairs, 64 overflows and the box.
//! [`Atlas::terms`] is that full evaluation. It reads the placements only and is the oracle
//! the incremental path is tested against.
//!
//! # Expected outcome
//!
//! For the instance of seed 2026 (`Atlas::scattered(&mut SplitMix64::new(2026))`), whose
//! rectangles cover 337,472 square pixels in total:
//!
//! | | overlap | overflow | bounding area | fill of the box |
//! |---|---:|---:|---:|---:|
//! | initial, scattered | 48,404 | 41,408 | 1,265,301 | n/a |
//! | best after 300,000 proposals | 0 | 0 | 423,078 | 79.8 % |
//! | best after 2,000,000 proposals | 0 | 0 | 370,840 | 91.0 % |
//!
//! These figures are exact and reproducible; `pack` prints them together with a picture of
//! the atlas. Other seeds end between 90 % and 93 % fill after two million proposals, which
//! take about half a second on a desktop core:
//!
//! ```text
//! cargo run --release -p rectangle-packing --features std --bin pack -- 2026 2000000
//! ```
//!
//! `cargo bench -p rectangle-packing` runs the same annealing path with three evaluation
//! strategies. On the machine the example was written on:
//!
//! | strategy | ns/proposal | energy terms/proposal | heap bytes/proposal |
//! |---|---:|---:|---:|
//! | full copy + full evaluation | 3811 | 2081 | 0 |
//! | in place + full evaluation | 3860 | 2081 | 0 |
//! | in place + delta evaluation | 220 | 11 | 0 |
//!
//! # Examples
//!
//! Anneal in slices of 1024 proposals and keep the best layout in caller-provided storage:
//!
//! ```
//! use rectangle_packing::{Atlas, Mover, Placement, RECTS, SplitMix64, cooling};
//! use temper_san::{Annealer, Budget, Error, StopReason, Symmetric};
//!
//! let mut rng = SplitMix64::new(2026);
//! let mut atlas = Atlas::scattered(&mut rng);
//! assert!(!atlas.terms().is_valid());
//!
//! let storage = [Placement::default(); RECTS];
//! let mut annealer = Annealer::with_checkpoint(cooling(20_000)?, &atlas, storage)?
//!     .with_step_limit(20_000);
//! let mut proposal = Symmetric(Mover);
//!
//! loop {
//!     let mut frame = Budget::Steps(1024);
//!     let progress = annealer.advance(&mut atlas, &mut proposal, &mut rng, &mut frame)?;
//!
//!     if progress.stop == StopReason::Completed {
//!         break;
//!     }
//! }
//!
//! annealer.restore_best(&mut atlas);
//!
//! let best = atlas.terms();
//! assert_eq!(best.energy(), annealer.state().best_energy);
//! assert!(best.overlap + best.overflow < 100);
//! # Ok::<(), Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod atlas;
mod cooling;
mod extremes;
mod geometry;
mod grid;
mod moves;
mod rng;
mod terms;

pub use atlas::{Atlas, FULL_EVALUATION_TERMS, Undo};
pub use cooling::{FINAL_TEMPERATURE, INITIAL_TEMPERATURE, cooling};
pub use geometry::{Footprint, Placement, Size};
pub use moves::{Changes, Move, Mover};
pub use rng::SplitMix64;
pub use terms::{OVERFLOW_WEIGHT, OVERLAP_WEIGHT, Terms, TermsDelta};

/// Edge length of the square atlas in pixels.
pub const ATLAS: u32 = 1024;

/// Number of rectangles to pack.
pub const RECTS: usize = 64;

/// Shortest side a generated rectangle can have, in pixels.
pub const MIN_SIDE: u16 = 16;

/// Longest side a generated rectangle can have, in pixels.
pub const MAX_SIDE: u16 = 144;
