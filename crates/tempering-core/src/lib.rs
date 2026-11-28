//! Shared execution contracts for the tempering and femto solvers.
//!
//! This crate holds only what every solver needs regardless of the mathematics it implements:
//!
//! - [`Budget`] and [`Work`]: deterministic limits on how much work one call may perform.
//! - [`Progress`] and [`StopReason`]: what a budgeted call did and why it returned.
//! - [`Error`]: a `Copy` error enum without heap-allocated payloads.
//! - [`Workspace`] and [`Scratch`]: contracts for caller-provided scratch memory.
//!
//! The crate is `#![no_std]`, never allocates, contains no `unsafe` code and has no
//! dependencies by default. It deliberately contains no optimizer and no discretization code.
//!
//! # Features
//!
//! - `gradient`: the [`gradient`] module: differentiation contracts, finite-difference checks
//!   and a budgeted L-BFGS, shared by the annealer and the finite element solvers. Pulls in
//!   `libm`.
//! - `search-core`: the [`search`] module, which lets a [`Budget`] act as a budget of the
//!   planning-and-search crates and runs a solver of this family under one of theirs. Pulls
//!   in `search-core` without its default features, so the crate stays allocation-free.
//! - `serde`: `Serialize` and `Deserialize` for [`Work`], [`Budget`], [`Progress`],
//!   [`StopReason`] and [`Error`], so they can be part of a checkpoint. Pulls in `serde`
//!   without its default features.
//!
//! # Budgets are counters, not clocks
//!
//! All budgets count deterministic units. Two runs with the same inputs and the same budget
//! perform the same work on every target, which makes a solver resumable across game frames
//! or control-loop ticks without changing its result. Wall-clock deadlines are intentionally
//! absent from this crate.
//!
//! # Examples
//!
//! ```
//! use tempering_core::{Budget, Work};
//!
//! let mut budget = Budget::WorkUnits(10);
//! let step = Work::new(1, 1, 4);
//!
//! assert!(budget.charge(step).is_ok());
//! assert!(budget.charge(step).is_ok());
//! assert!(!budget.can_afford(step));
//! assert_eq!(budget.remaining(), 2);
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod budget;
mod error;
#[cfg(feature = "gradient")]
pub mod gradient;
mod progress;
#[cfg(kani)]
mod proofs;
mod scratch;
#[cfg(feature = "search-core")]
pub mod search;

pub use budget::{Budget, Work};
pub use error::Error;
pub use progress::{Progress, StopReason};
pub use scratch::{Scratch, Workspace, ensure_capacity};

/// Doctests for the code examples in README.md (not part of the API).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
