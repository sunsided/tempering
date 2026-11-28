//! Allocation-free linear solves for the `femto` finite element stack.
//!
//! The crate turns the element kernels of `femto-core` into global operators and
//! solves them, in memory the caller provides:
//!
//! ```mermaid
//! flowchart TD
//!     M[MeshView] --> MF[matrix_free: Diffusion, Elasticity]
//!     M --> P[csr::build_pattern]
//!     P --> A[assembly: diffusion, elasticity]
//!     A --> C[CsrView]
//!     MF --> L[LinearOperator + Diagonal]
//!     C --> L
//!     L --> D[Constrained: Dirichlet mask]
//!     D --> S[ConjugateGradient, Minres, Gmres]
//!     J[Identity, Jacobi, IncompleteCholesky] --> S
//!     W[Workspace: caller buffer] --> S
//!     B[Budget] --> S
//! ```
//!
//! - [`csr`]: [`CsrView`], [`CsrMut`] and the sparsity pattern of a mesh.
//! - [`assembly`]: element matrices scattered into a [`CsrMut`].
//! - [`matrix_free`]: the same operators applied element by element, with no matrix.
//! - [`Diagonal`]: what a Jacobi preconditioner needs from an operator.
//! - [`preconditioner`]: the preconditioners [`Identity`](preconditioner::Identity),
//!   [`Jacobi`](preconditioner::Jacobi) and
//!   [`IncompleteCholesky`](preconditioner::IncompleteCholesky) (IC(0)).
//! - [`ConjugateGradient`]: a resumable, budgeted conjugate gradient solver for symmetric
//!   positive definite operators.
//! - [`Minres`]: the same for symmetric operators that may be indefinite.
//! - [`Gmres`]: restarted, right-preconditioned GMRES for operators without symmetry.
//!
//! | Solver | Operator | Memory (vectors) |
//! |---|---|---|
//! | [`ConjugateGradient`] | symmetric positive definite | 3, or 4 preconditioned |
//! | [`Minres`] | symmetric | 6 |
//! | [`Gmres`] | any | `m + 2` for restart length `m` |
//!
//! Assembled and matrix-free operators implement the same traits and are interchangeable in
//! every solver. The crate is `#![no_std]`, never allocates and contains no `unsafe` code.
//!
//! # Budgets
//!
//! [`ConjugateGradient::advance`], [`Minres::advance`] and [`Gmres::advance`] take a
//! [`temper_core::Budget`]. One operator application is one work unit and one
//! evaluation; one iteration is one step. A solve interrupted by
//! its budget continues exactly where it stopped, and takes the same path however the work
//! is sliced.
//!
//! # Examples
//!
//! Solving a small symmetric positive definite system stored in CSR form:
//!
//! ```
//! use temper_core::{Budget, StopReason};
//! use femto_solve::preconditioner::Identity;
//! use femto_solve::{ConjugateGradient, Criteria, CsrView, Workspace};
//!
//! // [ 4 1 ]       [ 1 ]
//! // [ 1 3 ] x  =  [ 2 ]
//! let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[4.0_f64, 1.0, 1.0, 3.0])?;
//! let rhs = [1.0, 2.0];
//! let mut x = [0.0; 2];
//!
//! let mut buffer = [0.0; 6];
//! let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &Identity)?;
//! let mut solver = ConjugateGradient::new(Criteria::relative(1e-12))?;
//! let mut budget = Budget::WorkUnits(10);
//!
//! let progress = solver.advance(&matrix, &Identity, &rhs, &mut x, &mut workspace, &mut budget)?;
//!
//! assert_eq!(progress.stop, StopReason::Converged);
//! assert!((x[0] - 1.0 / 11.0).abs() < 1e-12);
//! assert!((x[1] - 7.0 / 11.0).abs() < 1e-12);
//! # Ok::<(), femto_core::Error>(())
//! ```
//!
//! # Checkpoints
//!
//! With the `serde` feature, [`ConjugateGradient`], [`Minres`], [`Gmres`] and [`Criteria`]
//! implement `Serialize` and `Deserialize`. The vectors of a solve live in the caller's
//! workspace ([`Workspace`], [`MinresWorkspace`], [`GmresWorkspace`]), so a checkpoint is
//! the solver plus the workspace buffer and `x`; restoring both continues the solve
//! bit-identically. Reading validates what the constructors validate. An
//! [`IncompleteCholesky`](preconditioner::IncompleteCholesky) factor is plain values in
//! caller storage: save [`factor`](preconditioner::IncompleteCholesky::factor) and restore
//! it with [`from_factor`](preconditioner::IncompleteCholesky::from_factor) instead of
//! factoring again.
//!
//! # Features
//!
//! - `serde`: the checkpoints above.
//! - `simd`: lane-parallel reductions, see [`vector`]. The default sequential sums stay the
//!   reference.

#![no_std]
#![forbid(unsafe_code)]

pub mod assembly;
mod cg;
pub mod csr;
mod gmres;
pub mod matrix_free;
mod minres;
mod operator;
pub mod preconditioner;
#[cfg(kani)]
mod proofs;
#[cfg(test)]
mod testing;
pub mod vector;
mod workspace;

pub use cg::{ConjugateGradient, Criteria, ResidualStats};
pub use csr::{CsrMut, CsrView};
pub use femto_core::Error;
pub use femto_core::operator::LinearOperator;
pub use gmres::{Gmres, GmresWorkspace};
pub use minres::{Minres, MinresWorkspace};
pub use operator::Diagonal;
pub use workspace::Workspace;
