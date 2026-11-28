//! [`nalgebra`] adapter for `temper-san`: annealing a function of a vector.
//!
//! `temper-san` anneals any state that offers reversible moves, and leaves the state to the
//! caller. For the common continuous case, a point in `Rᴺ` and a function to minimize over
//! it, this crate supplies that state: [`Continuous`] holds an `SVector<S, N>` and an
//! objective and implements [`ReversibleProblem`](temper_san::ReversibleProblem) and
//! [`Snapshot`](temper_san::Snapshot). Two symmetric move generators come with it:
//!
//! - [`BoxStep`] displaces every coordinate at once, uniformly within a box.
//! - [`AxisStep`] displaces one randomly chosen coordinate.
//!
//! ```mermaid
//! flowchart LR
//!     F[objective: Fn of SVector] --> C[Continuous]
//!     X[start: SVector] --> C
//!     B[BoxStep or AxisStep] -->|displacement| A[temper_san::Annealer]
//!     C --> A
//!     A -->|accepted moves| C
//!     C --> P[position: SVector]
//! ```
//!
//! The vector is statically sized and lives inline, so the crate is `#![no_std]`, never
//! allocates and contains no `unsafe` code. A move is a displacement vector, which makes
//! custom proposals a matter of returning an `SVector`.
//!
//! # Cost model
//!
//! The objective is a black box: every proposal evaluates it once in full, and that is one
//! work unit. An objective that decomposes into local terms is better served by its own
//! [`ReversibleProblem`](temper_san::ReversibleProblem) with an incremental delta.
//!
//! # Examples
//!
//! Minimizing the Rosenbrock function from a poor starting point:
//!
//! ```
//! use nalgebra::Vector2;
//! use temper_nalgebra::{BoxStep, Continuous};
//! use temper_san::rng::Xoshiro256PlusPlus;
//! use temper_san::{Annealer, Budget, Geometric, Symmetric};
//!
//! let rosenbrock = |p: &Vector2<f64>| (1.0 - p.x).powi(2) + 100.0 * (p.y - p.x * p.x).powi(2);
//! let mut problem = Continuous::new(rosenbrock, Vector2::new(-1.5, 2.0));
//! let mut best = Vector2::zeros();
//!
//! let schedule = Geometric::new(1.0, 0.9995)?;
//! let mut annealer =
//!     Annealer::with_checkpoint(schedule, &problem, &mut best)?.with_step_limit(40_000);
//! let mut proposal = Symmetric(BoxStep::new(0.1)?);
//! let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
//!
//! annealer.advance(&mut problem, &mut proposal, &mut rng, &mut Budget::Steps(40_000))?;
//! annealer.restore_best(&mut problem);
//!
//! assert!(annealer.state().best_energy < 1e-2);
//! assert!((problem.position() - Vector2::new(1.0, 1.0)).norm() < 0.2);
//! # Ok::<(), temper_san::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod continuous;
mod step;

pub use continuous::{Continuous, Restore};
pub use nalgebra;
pub use step::{AxisStep, BoxStep};
