//! Small finite elements for games, browsers and microcontrollers.
//!
//! `femto` is the front door of the crate family. It re-exports the layers under one name:
//!
//! | Path | Crate | Contents |
//! |---|---|---|
//! | `femto::*` | `femto-core` | scalars, quadrature, elements, materials, kernels, boundary masks, operator contracts |
//! | [`solve`] | `femto-solve` | CSR views, assembly, matrix-free operators, budgeted CG and Jacobi-PCG |
//! | [`dynamics`] | `femto-dynamics` | hyperelastic tetrahedra, Newton with line search, implicit Euler and Newmark |
//!
//! Depend on the layer crates directly to keep a build minimal; depend on `femto` for
//! convenience. Either way nothing allocates, nothing needs the standard library, and there
//! is no `unsafe` code.
//!
//! # Examples
//!
//! ```
//! use femto::element::{AffineCell, Tri3};
//! use femto::solve::CsrView;
//!
//! let cell = Tri3::new([[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
//! let values = [cell.measure()];
//! let matrix = CsrView::new(&[0_u32, 1], &[0], &values)?;
//!
//! assert_eq!(matrix.get(0, 0), Some(0.5));
//! # Ok::<(), femto::Error>(())
//! ```
//!
//! # Features
//!
//! - `serde`: checkpoints of solver and integrator state, see `femto_solve` and
//!   `femto_dynamics`.
//! - `simd`: lane-parallel reductions in the solvers. Deterministic on every target, but
//!   rounded differently from the default sequential sums; see `femto_solve::vector`.

#![no_std]
#![forbid(unsafe_code)]

pub use femto_core::*;

/// Linear solves: sparse matrices, matrix-free operators and conjugate gradients.
pub mod solve {
    pub use femto_solve::*;
}

/// Nonlinear solid dynamics: hyperelastic bodies, Newton's method and time integration.
pub mod dynamics {
    pub use femto_dynamics::*;
}
