//! A soft cantilever simulated with projective dynamics, validated against Newton's method.
//!
//! The as-rigid-as-possible energy `k / 2 |F - R|^2` of a [`Strain`](femto::pd::Strain)
//! constraint is exactly the corotational energy `mu |S - I|^2` of `femto::dynamics` with
//! `mu = k / 2` and no volumetric term (Poisson's ratio zero). The same tetrahedral beam,
//! clamped at one end and loaded by its weight, therefore has one static equilibrium for
//! both backends:
//!
//! ```mermaid
//! flowchart LR
//!     B[Beam: Kuhn tetrahedra, lumped masses, clamped face] --> N[reference: `femto::dynamics` Newton, StaticProblem]
//!     B --> P[`femto::pd`: pins, strains, damping, run to rest]
//!     N --> C[compare tip deflections]
//!     P --> C
//! ```
//!
//! Projective dynamics reaches that equilibrium as a fixed point of its time steps, which
//! is what the integration tests check, together with frame budgets and stability under
//! few iterations. The `pd_cantilever` binary prints the convergence table.
//!
//! The library is `#![no_std]` with `alloc`; the crates it drives never allocate.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod beam;

pub use beam::{Beam, EARLY_FRAME, FRAME, Model, Settling};
