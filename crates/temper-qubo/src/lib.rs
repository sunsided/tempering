//! Runs [`temper_san`] as a classical sampler for [`planning_qubo`] models.
//!
//! `planning-qubo` encodes planning, scheduling and assignment problems as QUBO models and
//! decodes samples back into plans. It defines a [`Sampler`](planning_qubo::Sampler)
//! interface for whatever produces the samples. This crate implements that interface on
//! the annealing engine of `temper-san`:
//!
//! - [`Annealing`]: simulated annealing with a geometric schedule.
//! - [`Tempering`]: parallel tempering over `N` replicas on a temperature ladder.
//! - [`QuboState`]: an assignment of a [`Model`] as a
//!   [`ReversibleProblem`](temper_san::ReversibleProblem), for callers who drive an
//!   [`Annealer`](temper_san::Annealer) themselves, for example with threshold accepting,
//!   an adaptive schedule or an observer.
//! - [`Flips`]: the single-bit flip proposal, in sweep order or uniformly random.
//! - [`Groups`] and [`Moves`]: moves inside and between exactly-one groups, which change a
//!   choice without breaking its constraint.
//! - `factors` (feature `factors`): QUBO terms as factors of a `temper-factors` graph, to
//!   mix them with terms that are not quadratic.
//!
//! ```mermaid
//! graph LR
//!     problem[planning problem] -->|planning-qubo: encode| qubo[Qubo]
//!     qubo -->|"Sampler::sample(model, budget)"| sampler["Annealing / Tempering"]
//!     sampler -->|"Model + QuboState"| engine["temper-san: Annealer / ParallelTempering"]
//!     engine -->|best assignment| sample[Sample]
//!     sample -->|planning-qubo: decode| plan[plan + violations]
//! ```
//!
//! # What the engine adds
//!
//! - **Constant-time rejections.** A [`QuboState`] caches the local field of every
//!   variable. Evaluating a flip is one lookup; only an accepted flip walks its row.
//! - **Integer runs.** With [`i64`] coefficients the acceptance test is integer
//!   arithmetic at a fixed-point temperature: no floating point, exact energies and the
//!   same sample on every target.
//! - **Replica exchange.** [`Tempering`] crosses the penalty barriers that a single
//!   annealing run freezes behind.
//!
//! - **Group moves.** One-hot constraints put a penalty wall between any two valid
//!   choices, and the wall grows with the penalty weight. Tell a sampler where the
//!   [`Groups`] are, and it also proposes moves that stay inside the constraints, so the
//!   penalty weight no longer decides whether the optimum is found.
//!
//! # Budgets
//!
//! Both samplers count their work as a [`Work`](temper_core::Work) and stop on any
//! `search-core` budget over it, as the sampler interface asks: a closure, `Unlimited`, or
//! a plain [`temper_core::Budget`], which implements the `search-core` trait. The budget
//! is asked before every flip proposal, so a limit of `n` stops after exactly `n`.
//!
//! The crate is `#![no_std]`, needs `alloc` (as `planning-qubo` does) and contains no
//! `unsafe` code.
//!
//! # Examples
//!
//! ```
//! use planning_qubo::{Sampler, Unlimited, assignment};
//! use temper_qubo::{Annealing, Settings};
//! use temper_san::rng::Xoshiro256PlusPlus;
//!
//! // Two tasks, two agents, one task per agent.
//! let costs = [[4, 1], [2, 3]];
//! let encoding = assignment::encode(&costs, &[1, 1], 11)?;
//!
//! let rng = Xoshiro256PlusPlus::seed_from_u64(1);
//! let mut sampler = Annealing::new(rng, Settings::from_model(100));
//! let run = sampler.sample(encoding.problem().qubo(), Unlimited)?;
//! let decoded = encoding.decode(run.sample.bits);
//!
//! assert_eq!(decoded.agents, [Some(1), Some(0)]);
//! assert_eq!(decoded.cost, 3);
//! assert!(decoded.violations.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod annealing;
mod best;
mod change;
mod error;
#[cfg(feature = "factors")]
pub mod factors;
mod flips;
mod groups;
mod model;
mod moves;
mod settings;
mod state;
mod tempered;
#[cfg(target_has_atomic = "ptr")]
mod tempering;

pub use annealing::Annealing;
pub use change::Move;
pub use error::{GroupOutOfRange, SampleError};
pub use flips::{Flips, Order};
pub use groups::Groups;
pub use model::Model;
pub use moves::Moves;
pub use settings::Settings;
pub use state::QuboState;
pub use tempered::Tempered;
#[cfg(target_has_atomic = "ptr")]
pub use tempering::Tempering;
