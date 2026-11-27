//! Reusable neighbourhood operators for [`temper_san`]: the moves that most combinatorial
//! and continuous problems are annealed with, as small values with an exact inverse.
//!
//! Every operator comes in two parts:
//!
//! - a **move**, a `Copy` value that describes one local change and knows how to apply it
//!   to caller-owned storage and how to invert it, and
//! - a **generator**, a [`Proposal`](temper_san::Proposal) that draws such moves for any
//!   problem that exposes the shape it needs (its length, its edges, its coordinates) and
//!   whose [`Move`](temper_san::TransactionalProblem::Move) can be built from the move.
//!
//! | Representation | Shape trait | Moves | Generators |
//! |---|---|---|---|
//! | ordered items (tours, schedules, layouts) | [`Sequence`] | [`Swap`], [`Relocate`], [`Reverse`] (2-opt), [`Rotate`] (or-opt) | [`Swaps`], [`Relocations`], [`Reversals`], [`Rotations`] |
//! | active prefix of a pool (pick and order) | [`Selection`] | [`Membership`] (insert, remove) | [`InsertRemove`] |
//! | ordered partition (routes, groups) | [`Partition`] | [`Toggle`] (split, merge) | [`SplitMerge`] |
//! | edge list | [`EdgeList`] | [`Rewire`], [`EdgeSwap`] | [`Rewirings`], [`EdgeSwaps`] |
//! | real coordinates | [`Point`] | [`Nudge`], [`Shift`] | [`Nudges`], [`Shifts`] |
//!
//! [`Mix`] combines generators with fixed integer weights, so one annealer can use 2-opt
//! most of the time and an occasional relocation. [`path_delta`] computes the energy change
//! of a sequence move on a path or tour objective from the at most four links it changes.
//!
//! # Symmetry
//!
//! Every generator here proposes the inverse of each move it can draw with the same
//! probability, so it is a symmetric kernel and needs no Metropolis-Hastings correction:
//! wrap it in [`Symmetric`](temper_san::Symmetric). A fixed-weight [`Mix`] of symmetric
//! kernels is symmetric too. Where a move kind is impossible in the current state (an
//! empty pool, a one-element sequence), the generator proposes a no-op instead of drawing
//! again, which keeps the kernel symmetric and the random-number consumption fixed.
//!
//! # Undo
//!
//! Moves carry what their inverse needs. [`Nudge`] and [`Shift`] store the old coordinate
//! values instead of a difference, so undoing a floating-point move restores the state bit
//! for bit.
//!
//! # Examples
//!
//! A tour annealed with a mixture of 2-opt and relocations:
//!
//! ```
//! use temper_san::Budget;
//! use temper_moves::{Mix, Relocations, Reversals, SequenceMove, Sequence, TourMove, path_delta, Closure};
//! use temper_san::{Annealer, Evaluation, Geometric, ReversibleProblem, Symmetric};
//! use temper_san::rng::SplitMix64;
//!
//! /// Eight cities on a line; the tour length is the sum of gaps between neighbours.
//! struct Tour([u8; 8]);
//!
//! /// Distance between two cities.
//! fn gap(a: &u8, b: &u8) -> f64 {
//!     f64::from(a.abs_diff(*b))
//! }
//!
//! impl Sequence for Tour {
//!     fn sequence_len(&self) -> usize {
//!         self.0.len()
//!     }
//! }
//!
//! impl ReversibleProblem for Tour {
//!     type Move = TourMove;
//!     type Undo = TourMove;
//!     type Energy = f64;
//!
//!     fn energy(&self) -> f64 {
//!         (0..8).map(|i| gap(&self.0[i], &self.0[(i + 1) % 8])).sum()
//!     }
//!
//!     fn evaluate(&self, mv: &TourMove) -> Evaluation<f64> {
//!         Evaluation::with_work(path_delta(mv, &self.0, Closure::Closed, gap), 4)
//!     }
//!
//!     fn apply(&mut self, mv: &TourMove, _delta: f64) -> TourMove {
//!         mv.apply(&mut self.0);
//!         mv.inverse()
//!     }
//!
//!     fn undo(&mut self, undo: TourMove) {
//!         undo.apply(&mut self.0);
//!     }
//! }
//!
//! let mut tour = Tour([3, 7, 0, 5, 1, 6, 2, 4]);
//! let mut proposal = Symmetric(Mix::new((Reversals, Relocations), [3, 1])?);
//! let mut rng = SplitMix64::new(7);
//! let mut annealer = Annealer::new(Geometric::between(4.0, 0.01, 4_000)?, &tour)?
//!     .with_step_limit(4_000);
//!
//! annealer.advance(&mut tour, &mut proposal, &mut rng, &mut Budget::Steps(4_000))?;
//!
//! // The shortest closed tour over 0..=7 on a line is twice the span.
//! assert_eq!(annealer.state().best_energy, 14.0);
//! # Ok::<(), temper_san::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod continuous;
mod float;
mod graph;
pub mod index;
mod mix;
mod partition;
mod selection;
mod sequence;

pub use continuous::{Kernel, Nudge, Nudges, Point, Shift, Shifts, Step, Temperature, reflect};
pub use float::Float;
pub use graph::{Edge, EdgeList, EdgeSwap, EdgeSwaps, Rewire, Rewirings};
pub use mix::Mix;
pub use partition::{Partition, SplitMerge, Toggle, groups};
pub use selection::{InsertRemove, Membership, Selection};
pub use sequence::{
    Closure, Link, Links, Relocate, Relocations, Reversals, Reverse, Rotate, Rotations, Sequence,
    SequenceMove, Swap, Swaps, TourMove, path_delta,
};
