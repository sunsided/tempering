//! Desktop adapter from the `femto` finite element stack to [`faer`].
//!
//! `femto-solve` assembles into caller-owned CSR storage and solves with conjugate
//! gradients, without allocating. On a desktop, a sparse direct solver is often the better
//! tool: it does not care about the condition number, it solves many right-hand sides for
//! the price of one factorization, and it handles matrices that are not positive definite.
//! This crate hands an assembled [`CsrView`](femto_solve::CsrView) to `faer` and wraps its
//! sparse factorizations behind slices, the vector type of the rest of the stack.
//!
//! ```mermaid
//! flowchart TD
//!     C[CsrView: assembled matrix] --> R[convert::sparse_rows]
//!     C --> CC[convert::sparse_cols]
//!     C --> K[convert::constrained_cols]
//!     M[DofMask: Dirichlet] --> K
//!     CC --> CH[Cholesky]
//!     K --> CH
//!     CC --> LU[Lu]
//!     K --> LU
//!     CH --> S[solve_in_place: slice in, slice out]
//!     LU --> S
//! ```
//!
//! - [`convert`]: an assembled matrix as a `faer` sparse matrix, optionally with a Dirichlet
//!   mask worked into its entries.
//! - [`Cholesky`]: sparse `L Lᵀ` for symmetric positive definite matrices.
//! - [`Lu`]: sparse `L U` with partial pivoting for everything else.
//!
//! Unlike the crates it adapts, this one needs the standard library and allocates. It is a
//! separate crate so that `femto-solve` keeps its empty dependency list; nothing in the
//! `femto` stack depends on it.
//!
//! # Dirichlet conditions
//!
//! `femto` imposes Dirichlet values with the matrix-free
//! [`Constrained`](femto_core::operator::Constrained) operator, `P A P + (I - P)`. A
//! factorization needs that operator as a matrix, which is what
//! [`convert::constrained_cols`], [`Cholesky::constrained`] and [`Lu::constrained`] build.
//! The right-hand side is prepared exactly as for conjugate gradients, with
//! [`Constrained::constrain_rhs`](femto_core::operator::Constrained::constrain_rhs).
//!
//! # Examples
//!
//! The system of the `femto-solve` introduction, solved directly:
//!
//! ```
//! use femto_faer::Cholesky;
//! use femto_solve::CsrView;
//!
//! // [ 4 1 ]       [ 1 ]
//! // [ 1 3 ] x  =  [ 2 ]
//! let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[4.0_f64, 1.0, 1.0, 3.0])?;
//! let factor = Cholesky::new(&matrix)?;
//!
//! let mut x = [1.0, 2.0];
//! factor.solve_in_place(&mut x)?;
//!
//! assert!((x[0] - 1.0 / 11.0).abs() < 1e-14);
//! assert!((x[1] - 7.0 / 11.0).abs() < 1e-14);
//! # Ok::<(), femto_faer::Error>(())
//! ```

#![forbid(unsafe_code)]

pub mod convert;
mod direct;
mod error;

pub use direct::{Cholesky, Lu};
pub use error::Error;
pub use faer;
