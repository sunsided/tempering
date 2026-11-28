//! Resumable, budgeted simulated annealing over reversible in-place moves.
//!
//! Most annealing libraries ask the problem for a *new* candidate state per iteration and
//! evaluate it from scratch. This crate inverts that: the caller owns one state, the problem
//! describes a small [`Move`](ReversibleProblem::Move), and the engine asks what the move
//! would change before anything is touched.
//!
//! - [`ReversibleProblem`]: `evaluate` on the untouched state, then `apply` in place, with
//!   `undo` as the exact inverse. The problem type is never cloned.
//! - [`TransactionalProblem`]: the protocol the annealer actually drives, `begin` then
//!   `commit` or `rollback`. Every `ReversibleProblem` implements it for free; implement it
//!   directly for problems that must make a move before they can score it.
//! - [`Evaluation`]: the energy change of a move together with the work it took to compute,
//!   which is what [`Budget::WorkUnits`] is charged.
//! - [`Energy`]: `f32` and `f64`, or `i32` and `i64` for an acceptance test without any
//!   floating-point operation, driven by a [`FixedTemperature`].
//! - [`Proposal`] and [`HastingsProposal`]: symmetric and asymmetric move generators. The
//!   asymmetric path carries the log-probabilities needed for the Metropolis-Hastings
//!   correction; [`Symmetric`] adapts the simple case. Either kind can read the current
//!   temperature through `propose_at`, for example to shrink its step size as the run cools.
//! - [`Schedule`]: [`Geometric`], [`Logarithmic`], [`FixedGeometric`], or any function of the
//!   step index through [`FromFn`]. Both geometric schedules can be built from a start
//!   temperature, an end temperature and a step count with `between`.
//! - [`rng`]: named generators with a portable output stream, for runs that must replay on
//!   another machine.
//! - [`Annealer`]: a state machine with [`step`](Annealer::step) for exactly one proposal and
//!   [`advance`](Annealer::advance) for as many proposals as a [`Budget`] allows.
//! - [`EnergyOnly`] and [`Checkpoint`]: remember the best energy only, or also copy the best
//!   state into caller-provided storage through [`Snapshot`].
//! - [`Lexicographic`]: several objectives in strict order of priority, for hard and soft
//!   constraints without penalty weights. An array of schedules cools each level.
//! - [`Acceptance`]: the rule that decides a proposal. [`Metropolis`] is simulated annealing;
//!   [`Threshold`] turns the same machine into threshold accepting and [`Descent`] into hill
//!   climbing, see [`Annealer::threshold_accepting`] and [`Annealer::hill_climbing`].
//! - [`LamSwartz`]: adaptive cooling that steers the temperature by the observed acceptance
//!   rate, so the temperature range does not have to be tuned by hand.
//! - [`ParallelTempering`]: a fixed number of replicas on a temperature ladder that exchange
//!   states, over a caller-provided array and without a heap. The sequential run is the
//!   reference; with the `std` feature a threaded executor reproduces it bit for bit.
//! - [`Observer`]: a callback or a [`Recorder`] over a caller-provided slice that sees every
//!   decided proposal of [`Annealer::advance_with`].
//!
//!
//! Built on the kernel, each in a module of its own:
//!
//! - [`moves`]: reusable neighbourhood operators with exact undo for sequences, selections,
//!   partitions, graphs and continuous points.
//! - [`factors`]: factor-graph energies, with delta evaluation derived from the graph.
//! - [`methods`]: further local-search methods on the kernel: generalized (Tsallis)
//!   annealing, Ingber's ASA, basin hopping, tabu search, population annealing and simulated
//!   quantum annealing.
//! - [`live`]: an engine-neutral frame driver with per-frame budgets, pacing and telemetry.
//! - `nalgebra` (feature `nalgebra`): anneal a function of a statically sized nalgebra vector.
//! - `qubo` (feature `qubo`): a classical sampler for `planning-qubo` models, by annealing
//!   and parallel tempering.
//!
//! The crate is `#![no_std]` and contains no `unsafe` code. Nothing allocates except the
//! `qubo` module, which needs `alloc` as `planning-qubo` does. The optional `std` feature
//! adds the threaded executor of parallel tempering and nothing else.
//!
//! # Checkpoints
//!
//! With the `serde` feature, an [`Annealer`], a [`ParallelTempering`] run, the schedules,
//! the acceptance rules, [`Stats`] and the generators in [`rng`] implement `Serialize` and
//! `Deserialize`. A checkpoint is the solver, the caller's problem state and generator, and
//! the budget: restoring all of them continues the run bit-identically, as if it had never
//! stopped. The problem state is the caller's to persist, as it is the caller's to own.
//! Reading a checkpoint validates what the constructors validate, so a corrupted one is an
//! error, not a run with broken invariants. Floating-point formats must round-trip exactly
//! and represent infinities (a proposal's reverse log-probability may be negative
//! infinity); binary formats such as `postcard` do, JSON does not.
//!
//! # Floating-point and integer energies
//!
//! With `f32` or `f64` energies, logarithms come from the pure-Rust `libm` on every target,
//! so that the same software routine decides acceptance on a desktop and on a
//! microcontroller. With `i32` or `i64` energies the whole acceptance test is integer
//! arithmetic, see [`accept_integer`]: nothing is left to the platform, and a core without a
//! floating-point unit links no software floating point. Asymmetric proposals report their
//! probabilities as [`FixedLogProbability`] and are corrected by
//! [`accept_integer_hastings`], again without floating point.
//!
//! # Runtime checks
//!
//! Inputs that would silently corrupt a run are reported as an [`Error`] instead. The checks
//! are a few comparisons per proposal and are always on:
//!
//! | Condition | Error | Detected |
//! |---|---|---|
//! | Initial or resynced energy is NaN | [`Error::NonFiniteEnergy`] | when the annealer is created, on [`Annealer::resync`] |
//! | Energy change of a move is NaN | [`Error::NonFiniteEnergy`] | before the decision; the trial is rolled back |
//! | Temperature is NaN, negative or infinite | [`Error::InvalidTemperature`] | before a proposal is drawn |
//! | Proposal log-probability is NaN or `+∞`, or the forward one is `-∞` | [`Error::InvalidProbability`] | before the decision; the trial is rolled back |
//! | Schedule parameter outside its range | [`Error::InvalidParameter`] | when the schedule is created |
//!
//! After an error the problem is in the state it had before the failing proposal, and the
//! step counter has not advanced. An energy change of `+∞` is not an error: it marks a
//! forbidden state and is never accepted.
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
//! portable output stream, such as the ones in [`rng`], and either integer energies or floating-point energies whose
//! arithmetic is exact (for example integer-valued floats) or behaves identically on both
//! targets.
//!
//! # Examples
//!
//! Sorting by adjacent swaps, annealed in slices of 64 proposals:
//!
//! ```
//! use rand_core::Rng;
//! use tempering_core::{Budget, Error, StopReason};
//! use tempering::{Annealer, Evaluation, Geometric, Proposal, ReversibleProblem, Symmetric};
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
//!     fn evaluate(&self, &left: &usize) -> Evaluation<f32> {
//!         let mut swapped = Line(self.0);
//!         swapped.0.swap(left, left + 1);
//!
//!         // Three pairs before and three after: six energy terms visited.
//!         Evaluation::with_work(swapped.local(left) - self.local(left), 6)
//!     }
//!
//!     fn apply(&mut self, &left: &usize, _delta: f32) -> usize {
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

#[cfg(feature = "qubo")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod accept;
mod acceptance;
mod annealer;
mod best;
pub mod contract;
mod energy;
mod evaluation;
pub mod factors;
mod fixed;
mod integer;
mod lexicographic;
pub mod live;
mod log_probability;
pub mod methods;
pub mod moves;
#[cfg(feature = "nalgebra")]
pub mod nalgebra;
mod observer;
mod problem;
#[cfg(kani)]
mod proofs;
mod proposal;
#[cfg(feature = "qubo")]
pub mod qubo;
mod real;
pub mod rng;
mod schedule;
#[cfg(feature = "serde")]
mod serde_array;
mod stats;
mod tempering;
mod transactional;

pub use accept::{decide, log_acceptance};
pub use acceptance::{Acceptance, Descent, Metropolis, StrictDescent, Threshold};
pub use annealer::{AnnealState, Annealer, HillClimber, StepReport, ThresholdAccepting};
pub use best::{BestTracker, Checkpoint, EnergyOnly};
pub use energy::{Energy, LogProbability};
pub use evaluation::Evaluation;
pub use fixed::FixedTemperature;
pub use integer::{accept_integer, accept_integer_hastings};
pub use lexicographic::Lexicographic;
pub use log_probability::FixedLogProbability;
pub use observer::{Observer, Recorder, Unobserved};
pub use problem::{ReversibleProblem, Snapshot};
pub use proposal::{
    HastingsProposal, LogProbabilityOf, Proposal, Proposed, Symmetric, TemperatureOf,
};
pub use real::Real;
pub use schedule::{
    Constant, Decision, FixedGeometric, FromFn, Geometric, LamSwartz, Logarithmic, Schedule,
};
pub use stats::Stats;
pub use tempering::{
    ParallelTempering, SwapStats, accept_swap_integer, fixed_geometric_ladder, geometric_ladder,
    log_swap_acceptance,
};
pub use tempering_core::{Budget, Error, Progress, StopReason, Work};
pub use transactional::TransactionalProblem;

/// Doctests for the code examples in README.md (not part of the API).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
