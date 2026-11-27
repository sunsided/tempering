//! Dungeon placement by simulated annealing, evaluated incrementally.
//!
//! 32 rectangular rooms on a 128 by 128 grid start as a random, overlapping scatter and are
//! annealed into a layout that can be built: no two rooms overlap, nothing sticks out of the
//! grid and every room can be walked to from the entrance. The example exists to show what
//! `temper-san` is built around: a proposal is *evaluated on the untouched state* from the
//! few energy terms it affects, and only accepted moves mutate anything.
//!
//! # The problem
//!
//! | | |
//! |---|---|
//! | State | [`Dungeon`]: 32 [`Room`]s (a [`Rect`] and a [`Role`]) and a fixed [`Corridors`] graph, a spanning tree plus five loops |
//! | Moves | [`Move::Translate`] by up to 8 cells per axis, [`Move::Rotate`] by a quarter, [`Move::SwapRoles`] of two rooms |
//! | Energy | the weighted sum of the five terms of [`Breakdown`], all integers |
//!
//! The energy terms:
//!
//! - **Overlap**: cells shared by two footprints (a room plus one cell of wall).
//! - **Boundary**: footprint cells outside the grid.
//! - **Corridor distance**: Manhattan distance between the two rooms of every corridor.
//! - **Unreachable rooms**: rooms with no path to the entrance over corridors of at most
//!   [`MAX_CORRIDOR`] cells. This term is not local: one move can cut off half the map.
//! - **Thematic adjacency**: [`Role::affinity`] of every pair of rooms within [`NEAR`]
//!   cells. The treasury belongs next to the boss, not next to the entrance.
//!
//! A role is a node of the corridor graph, so swapping roles also swaps where the doors of
//! the two rooms lead. Without that move, rooms that ended up on the wrong side of a packed
//! cluster stay cut off; with it, they trade places with a room that is in the way.
//!
//! # How a move is evaluated
//!
//! ```mermaid
//! flowchart LR
//!     M[Move] --> B[Buckets: rooms near old and new rectangle]
//!     M --> C[Corridors of the moved room]
//!     B --> P[pair terms: overlap, thematic]
//!     C --> L[corridor lengths]
//!     L --> U{usable set changed?}
//!     U -- yes --> F[flood fill over bit masks]
//!     U -- no --> Z[reachability unchanged]
//!     P --> D[delta]
//!     L --> D
//!     F --> D
//!     Z --> D
//! ```
//!
//! [`Buckets`] is a grid of 16 by 16 cell buckets, each a `u32` with one bit per room. A
//! translated room asks it for the rooms near its old and new rectangle and re-evaluates
//! those pairs only. Reachability is cached as a bit mask and recomputed only when one of
//! the moved room's corridors crosses the length limit. On average a proposal visits about
//! 12 energy terms; a full evaluation visits 564 (496 pairs, 36 corridors, 32 boundary
//! terms) and floods the graph.
//!
//! # Trusting the delta
//!
//! [`Dungeon::breakdown`] is a full-energy oracle that reads no cache. Because every term is
//! an integer, incremental and full evaluation must agree *exactly*:
//!
//! - In debug builds, [`anneal`] compares the annealer's running energy and every cache
//!   with the oracle after every slice of at most 1024 proposals ([`assert_bookkeeping`]).
//! - Property tests walk random dungeons through random moves, including ones that throw
//!   rooms far out of the grid, and compare every delta, every cache and every undo.
//!
//! # Expected outcome
//!
//! `cargo run --release -p dungeon-incremental --features std` anneals seed 7 with the
//! default [`Settings`] (200 000 proposals, geometric cooling from 40) and prints:
//!
//! ```text
//!  initial: energy   9958 | overlap   417 | outside    0 | corridors 1821 | unreachable 30 | thematic   -5
//!     best: energy   -132 | overlap     0 | outside    0 | corridors   54 | unreachable  0 | thematic  -60
//! 200000 proposals, 23271 accepted (6531 uphill), best after 168313
//! 12.4 energy terms per proposal; a full evaluation visits 564
//! ```
//!
//! These numbers are the same on every run and every target: the generator is defined by
//! integer arithmetic and all energies are integers. The tests pin them as golden values.
//!
//! The default budget yields a valid layout for 299 of the seeds 0 to 299. Seed 256 ends
//! with rooms still cut off; simulated annealing gives no guarantee, and callers that need
//! one check [`Breakdown::is_valid`] and continue or restart.
//!
//! The Criterion benchmark (`cargo bench -p dungeon-incremental`) compares three ways to
//! evaluate one proposal. Measured on a shared cloud machine, so read the ratios, not the
//! absolute numbers:
//!
//! | Strategy | scattered layout | packed layout |
//! |---|---|---|
//! | copy the state, evaluate the copy in full | 1630 ns | 1810 ns |
//! | apply in place, evaluate in full, undo | 1870 ns | 2080 ns |
//! | delta from the caches | 103 ns (6 %) | 268 ns (15 %) |
//!
//! Whole annealing runs through the kernel, including drawing proposals and deciding them,
//! take 2750 ns per proposal with copies and 450 ns with deltas.
//!
//! # No allocation
//!
//! The crate is `#![no_std]` and does not link `alloc`, so the solver cannot allocate. A
//! test with a counting allocator confirms it for a complete run, kernel included.
//!
//! # Examples
//!
//! ```
//! use dungeon_incremental::{Dungeon, Settings, SplitMix64, anneal};
//!
//! let mut rng = SplitMix64::new(7);
//! let mut dungeon = Dungeon::generate(&mut rng);
//! let settings = Settings { steps: 20_000, ..Settings::default() };
//!
//! let outcome = anneal(&mut dungeon, &mut rng, &settings)?;
//!
//! assert!(outcome.best.total() < outcome.initial.total());
//! assert_eq!(dungeon.breakdown(), outcome.best);
//! # Ok::<(), temper_san::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod bits;
mod buckets;
mod corridors;
mod dungeon;
mod energy;
mod geometry;
mod moves;
mod render;
mod rng;
mod role;
mod solve;

pub use bits::Bits;
pub use buckets::Buckets;
pub use corridors::{CORRIDORS, Corridors};
pub use dungeon::Dungeon;
pub use energy::{
    BOUNDARY_WEIGHT, Breakdown, CORRIDOR_WEIGHT, MAX_CORRIDOR, NEAR, OVERLAP_WEIGHT, Room,
    THEME_WEIGHT, UNREACHABLE_WEIGHT,
};
pub use geometry::{GRID, Rect, WALL};
pub use moves::{Change, MAX_SHIFT, Move, RoomMoves};
pub use render::Map;
pub use rng::SplitMix64;
pub use role::Role;
pub use solve::{
    CHECK_INTERVAL, DungeonAnnealer, Outcome, Settings, anneal, assert_bookkeeping, new_annealer,
};

/// Number of rooms. One bit per room fits a `u32` room set exactly.
pub const ROOMS: usize = 32;
