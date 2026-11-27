//! A soft cantilever of tetrahedra, simulated with `femto::dynamics`.
//!
//! A bar of 2 m x 0.5 m x 0.5 m is clamped at one end and released under gravity. It is
//! soft enough to sag by about a quarter of its length, far outside the range of linear
//! elasticity, and it swings before damping brings it to rest.
//!
//! ```mermaid
//! flowchart LR
//!     B[block: Kuhn tetrahedra] --> C[Cantilever: mesh, masses, weight, clamp]
//!     C --> S[simulate: Integrator, one minimization per step]
//!     C --> E[equilibrium: Newton on the static problem]
//!     S --> R[Run: samples, sweeps, final state]
//! ```
//!
//! | Module | Contents |
//! |---|---|
//! | [`mesh`] | the structured tetrahedral [`Block`](mesh::Block) |
//! | [`scene`] | the [`Cantilever`], its [`Model`] and the static solve |
//! | [`run`] | [`Settings`], [`simulate`](Cantilever::simulate) and the recorded [`Run`] |
//!
//! The integration tests in `tests/it` assert the properties a game would rely on: a
//! force-free rest state, balanced internal forces, finite energies under large rotations,
//! no inverted cells, and convergence under time step and mesh refinement. The binary
//! `soft_body_tet` prints the motion as a table, or CSV with `--csv`.
//!
//! The library is `#![no_std]` with `alloc`: it keeps meshes and state vectors in `Vec`s.
//! The crates it drives never allocate.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod mesh;
pub mod run;
pub mod scene;

pub use run::{Run, Sample, Settings};
pub use scene::{Cantilever, Model};
