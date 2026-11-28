//! Differentiation contracts, finite-difference checks and a budgeted L-BFGS, without
//! allocation.
//!
//! Annealing settles discrete decisions; gradients settle continuous ones. This module holds
//! the continuous half of that split, written in the same style as the rest of the tempering
//! and femto crates: `#![no_std]`, no heap, no `unsafe`, every solver resumable under a
//! [`crate::Budget`].
//!
//! ```mermaid
//! flowchart TD
//!     D[Differentiable: value and gradient] --> H[HessianVector: H times v]
//!     D --> C[check: finite-difference gradients, slopes, H v]
//!     H --> C
//!     D --> L[Lbfgs: budgeted, box constraints]
//!     D --> P[Parameterized: read and write the parameters of a state]
//!     P --> R[Refinement: L-BFGS on an annealed state]
//!     L --> R
//! ```
//!
//! - [`Differentiable`] and [`HessianVector`]: the contracts a function implements.
//!   [`DifferencedHessian`] gives any function a Hessian action by differences of its
//!   gradient.
//! - [`check`]: compares analytic derivatives with central differences and reports a
//!   [`Discrepancy`](check::Discrepancy). This is how every gradient in the workspace is
//!   tested.
//! - [`Lbfgs`]: limited-memory BFGS with a backtracking line search, optional [`Bounds`],
//!   and a [`Budget`](crate::Budget) in evaluations.
//! - [`Parameterized`] and [`Refinement`]: refine the continuous parameters of a state that
//!   annealing found, with the discrete part frozen. See [`refine`] for the workflow.
//!
//! The module lives in `tempering-core`, behind the `gradient` feature, because both solver
//! families use it. `femto` implements [`Differentiable`] for its energies behind a
//! feature of the same name, and an annealing problem
//! implements [`Parameterized`] directly, so neither side has to depend on the other.

mod bounds;
pub mod check;
mod error;
mod float;
mod function;
mod lbfgs;
pub mod refine;
#[cfg(test)]
mod testing;
mod vector;

pub use bounds::Bounds;
pub use error::Error;
pub use float::Float;
pub use function::{DifferencedHessian, Differentiable, HessianVector};
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsStats};
pub use refine::{Parameterized, Refinement};
