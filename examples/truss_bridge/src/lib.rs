//! A truss bridge designed by simulated annealing and scored by a finite element solve.
//!
//! This is the example where the two halves of the workspace meet. `temper-san` changes the
//! discrete structure: which members exist, what they are made of, where the joints sit.
//! `femto` computes how each candidate carries the deck loads. The objective adds up
//!
//! ```text
//! mass + compliance_weight × compliance + stress_penalty + connectivity_penalty
//! ```
//!
//! Neither library knows the other. They are wired together here, at application level:
//!
//! ```mermaid
//! flowchart TD
//!     subgraph temper-san
//!         A[Annealer]
//!     end
//!     subgraph femto
//!         G[ConjugateGradient + Jacobi]
//!     end
//!     subgraph truss-bridge
//!         R[moves: Redesign] --> A
//!         A -- begin / commit / rollback --> B[bridge: Bridge]
//!         B --> D[design: Design]
//!         B --> N[analysis: Solver]
//!         N --> T[truss: Stiffness]
//!         T --> G
//!         B --> O[objective + connectivity]
//!         S[session: Session] --> A
//!         S -- Frame --> X[any display]
//!     end
//! ```
//!
//! | Module | Contents |
//! |---|---|
//! | [`layout`] | the ground structure: joints, candidate members, supports, loads |
//! | [`catalog`] | the [`Section`] of a member: absent or one of six profiles |
//! | [`design`] | the [`Design`] variables and the [`Move`]s that change them |
//! | [`truss`] | the pin-jointed truss as a matrix-free operator for `femto` |
//! | [`analysis`] | the static solve: displacements, stresses, compliance |
//! | [`connectivity`] | counting detached and dangling joints |
//! | [`objective`] | the [`Terms`] of the objective and their [`Weights`] |
//! | [`refine`] | L-BFGS on the joint positions of an annealed design |
//! | [`bridge`] | the [`Bridge`] as an apply-first `TransactionalProblem` |
//! | [`moves`] | the symmetric proposal kernel |
//! | [`session`] | a run cut into frames, with per-frame telemetry |
//! | [`view`] | members with positions and stresses, for drawing |
//!
//! # What this is not
//!
//! It is not a topology optimization solver. Sensitivities are used only to settle the
//! joint positions after annealing, see [`refine`]; there are no density filters and no
//! optimality criteria, and the result is a good design, not a proven optimum. The point is
//! the hybrid: a stochastic search over discrete decisions, with a continuous physical
//! model as its judge.
//!
//! The library is `#![no_std]`, never allocates and contains no `unsafe` code. A run fits
//! in about 7 kB of state.

#![no_std]
#![forbid(unsafe_code)]

pub mod analysis;
pub mod bridge;
pub mod catalog;
pub mod connectivity;
pub mod design;
mod error;
pub mod layout;
pub mod moves;
pub mod objective;
pub mod refine;
pub mod session;
pub mod truss;
pub mod view;

pub use bridge::{Bridge, Effort};
pub use catalog::Section;
pub use design::{Design, Move};
pub use error::Error;
pub use objective::{Terms, Weights};
pub use session::{Frame, Outcome, Session, Settings};
