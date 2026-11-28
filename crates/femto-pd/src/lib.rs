//! Projective dynamics for the `femto` family, without allocation.
//!
//! Projective dynamics (Bouaziz, Martin, Liu, Kavan and Pauly 2014) is the third way to
//! simulate deformable bodies in this workspace, between the two others:
//!
//! | Backend | Step | Converges to | Cost per step | Can fail |
//! |---|---|---|---|---|
//! | `femto-dynamics` | Newton on the incremental potential | the continuum solution | Hessian solves | line search, inversion |
//! | `femto-pd` | alternating local projections and one constant linear system | the same potential, linearly | sweeps and warm-started CG | no |
//! | `femto-xpbd` | per-constraint projections with compliance | a constraint equilibrium | sweeps | no |
//!
//! Each step minimizes an implicit Euler [`IncrementalPotential`] whose elastic part is a
//! sum of squared distances to constraint sets: [`Spring`]s, as-rigid-as-possible
//! tetrahedra ([`Strain`]) and [`Pin`]s. The local step projects every constraint, the
//! global step solves a symmetric positive definite system that does not change between
//! steps, and no iteration can raise the energy.
//!
//! ```mermaid
//! flowchart TD
//!     N[Nodes: positions, velocities, masses] --> P[Pd::step]
//!     C[Constraints: springs, strains, pins] --> P
//!     W[Workspace: two caller buffers] --> P
//!     B[Budget: iterations it can afford] --> P
//!     P --> R[StepReport]
//!     C --> E[IncrementalPotential: value and gradient]
//! ```
//!
//! Like its siblings the crate is `#![no_std]`, never allocates and contains no `unsafe`
//! code. It reuses the conjugate gradient solver and Jacobi preconditioner of
//! `femto-solve` and the polar decomposition of `femto-dynamics`.
//!
//! # Examples
//!
//! A 1 kg mass on a spring of 100 N/m hanging from a pinned node settles at the static
//! deflection `m g / k`:
//!
//! ```
//! use femto_pd::{Constraints, Nodes, Pd, PdConfig, Pin, Spring, Workspace};
//! use temper_core::Budget;
//!
//! let mut positions = [[0.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
//! let mut velocities = [[0.0; 3]; 2];
//! let masses = [1.0, 1.0];
//! let springs = [Spring { nodes: [0, 1], rest: 1.0, weight: 100.0 }];
//! let pins = [Pin { node: 0, target: [0.0, 0.0, 0.0], weight: 1e8 }];
//! let constraints = Constraints { springs: &springs, strains: &[], pins: &pins };
//!
//! let solver = Pd::new(PdConfig { damping: 5.0, ..PdConfig::new() })?;
//! let mut vectors = [[0.0; 3]; 6];
//! let mut scalars = [0.0; 14];
//! let mut workspace = Workspace::new(&mut vectors, &mut scalars, 2)?;
//! let mut nodes = Nodes::new(&mut positions, &mut velocities, &masses)?;
//!
//! for _ in 0..600 {
//!     solver.step(&mut nodes, constraints, &mut workspace, 1.0 / 60.0, &mut Budget::Steps(u32::MAX))?;
//! }
//!
//! let deflection: f64 = -nodes.positions()[1][1] - 1.0;
//! assert!((deflection - 9.81 / 100.0).abs() < 1e-3);
//! # Ok::<(), femto_core::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod constraint;
mod nodes;
mod potential;
mod solver;
mod system;

pub use constraint::{Constraints, Pin, Spring, Strain};
pub use femto_core::Error;
pub use nodes::{Nodes, Workspace};
pub use potential::IncrementalPotential;
pub use solver::{Pd, PdConfig, StepReport};

/// A point or vector in space, `[x, y, z]`, the same as `femto_xpbd::Vec3`.
pub type Vec3<S> = [S; 3];
