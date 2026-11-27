//! Resumable, budgeted simulated annealing over reversible in-place moves.
//!
//! Most annealing libraries ask the problem for a *new* candidate state per iteration and
//! evaluate it from scratch. This crate inverts that: the caller owns one state, the problem
//! describes a small [`Move`](ReversibleProblem::Move), and the engine asks what the move
//! would change before anything is touched.
//!
//! - [`ReversibleProblem`]: `delta_energy` on the untouched state, then `apply` in place, with
//!   `undo` as the exact inverse. The problem type is never cloned.
//! - [`Proposal`] and [`HastingsProposal`]: symmetric and asymmetric move generators. The
//!   asymmetric path carries the log-probabilities needed for the Metropolis-Hastings
//!   correction; [`Symmetric`] adapts the simple case.
//! - [`Schedule`]: [`Geometric`], [`Logarithmic`], or any function of the step index through
//!   [`FromFn`].
//! - [`Annealer`]: a state machine with [`step`](Annealer::step) for exactly one proposal and
//!   [`advance`](Annealer::advance) for as many proposals as a [`Budget`] allows.
//! - [`EnergyOnly`] and [`Checkpoint`]: remember the best energy only, or also copy the best
//!   state into caller-provided storage through [`Snapshot`].
//!
//! The crate is `#![no_std]`, never allocates and contains no `unsafe` code. Logarithms come
//! from the pure-Rust `libm`, on every target, so that the same software routine decides
//! acceptance on a desktop and on a microcontroller.
//!
//! # Determinism
//!
//! The annealer has no hidden inputs. The sequence of proposals, decisions and energies is a
//! function of the initial state, the schedule, the proposal and the random number generator
//! the caller passes in. In particular, it does **not** depend on how the work is sliced into
//! budgets: one call with a large budget and many calls with small budgets walk through the
//! same sequence. A proposal that did not fit into a budget is kept and executed first on the
//! next call, see [`Annealer::advance`].
//!
//! Bit-identical results across targets additionally need a random number generator with a
//! portable output stream and energies whose arithmetic is exact (for example integer-valued
//! floats), or identical floating-point behavior on both targets.
//!
//! # Examples
//!
//! Sorting by adjacent swaps, annealed in slices of 64 proposals:
//!
//! ```
//! use rand_core::Rng;
//! use temper_core::{Budget, Error, StopReason};
//! use temper_sa::{Annealer, Geometric, Proposal, ReversibleProblem, Symmetric};
//!
//! /// Eight values; the energy counts adjacent pairs that are out of order.
//! struct Line([u8; 8]);
//!
//! impl Line {
//!     /// Returns 1.0 if the pair starting at `left` is out of order, else 0.0.
//!     fn penalty(&self, left: usize) -> f32 {
//!         if left + 1 < 8 && self.0[left] > self.0[left + 1] { 1.0 } else { 0.0 }
//!     }
//!
//!     /// Sums the penalties of the at most three pairs a swap at `left` touches.
//!     fn local(&self, left: usize) -> f32 {
//!         (left.saturating_sub(1)..=left + 1).map(|pair| self.penalty(pair)).sum()
//!     }
//! }
//!
//! impl ReversibleProblem for Line {
//!     type Move = usize;
//!     type Undo = usize;
//!     type Energy = f32;
//!
//!     fn energy(&self) -> f32 {
//!         (0..7).map(|pair| self.penalty(pair)).sum()
//!     }
//!
//!     fn delta_energy(&self, &left: &usize) -> f32 {
//!         let mut swapped = Line(self.0);
//!         swapped.0.swap(left, left + 1);
//!         swapped.local(left) - self.local(left)
//!     }
//!
//!     fn apply(&mut self, &left: &usize) -> usize {
//!         self.0.swap(left, left + 1);
//!         left
//!     }
//!
//!     fn undo(&mut self, left: usize) {
//!         self.0.swap(left, left + 1);
//!     }
//! }
//!
//! /// Picks one of the seven adjacent pairs uniformly.
//! struct AdjacentSwap;
//!
//! impl Proposal<Line> for AdjacentSwap {
//!     fn propose<R: Rng + ?Sized>(&mut self, _: &Line, rng: &mut R) -> usize {
//!         (rng.next_u32() % 7) as usize
//!     }
//! }
//!
//! # /// A small deterministic generator for the example.
//! # struct Lcg(u64);
//! # impl rand_core::TryRng for Lcg {
//! #     type Error = core::convert::Infallible;
//! #     fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
//! #         self.try_next_u64().map(|value| (value >> 32) as u32)
//! #     }
//! #     fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
//! #         self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
//! #         Ok(self.0)
//! #     }
//! #     fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
//! #         dst.fill(0);
//! #         Ok(())
//! #     }
//! # }
//! let mut line = Line([5, 3, 8, 1, 7, 2, 6, 4]);
//! let mut rng = Lcg(42); // any `rand_core::Rng`
//! let mut proposal = Symmetric(AdjacentSwap);
//! let mut annealer = Annealer::new(Geometric::new(2.0, 0.99)?, &line)?.with_step_limit(2_000);
//!
//! // One slice per frame: 64 proposals, never more.
//! loop {
//!     let mut frame = Budget::Steps(64);
//!     let progress = annealer.advance(&mut line, &mut proposal, &mut rng, &mut frame)?;
//!
//!     if progress.stop == StopReason::Completed {
//!         break;
//!     }
//! }
//!
//! assert_eq!(annealer.state().step, 2_000);
//! assert!(annealer.state().best_energy <= 1.0);
//! # Ok::<(), Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod accept;
mod annealer;
mod best;
pub mod contract;
mod problem;
mod proposal;
mod real;
mod schedule;
mod stats;

pub use accept::{decide, log_acceptance};
pub use annealer::{AnnealState, Annealer, StepReport};
pub use best::{BestTracker, Checkpoint, EnergyOnly};
pub use problem::{ReversibleProblem, Snapshot};
pub use proposal::{HastingsProposal, Proposal, Proposed, Symmetric};
pub use real::Real;
pub use schedule::{FromFn, Geometric, Logarithmic, Schedule};
pub use stats::Stats;
pub use temper_core::{Budget, Cost, Error, Progress, StopReason};
