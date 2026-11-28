//! Extended position-based dynamics (XPBD) for the `femto` family, without allocation.
//!
//! XPBD is the other way to simulate deformable bodies in a game. Where
//! `femto-dynamics` discretizes a continuum material and minimizes an incremental
//! potential with Newton's method, XPBD moves particles directly to satisfy constraints,
//! one at a time, with a compliance that gives each constraint a physical stiffness. It
//! does not converge to the continuum solution, but every substep costs a fixed, small
//! amount of work and never fails, which is what an interactive scene needs.
//!
//! ```mermaid
//! flowchart TD
//!     P[Particles: positions, velocities, inverse masses] --> S[Xpbd::step]
//!     C[ConstraintSet: Group of Distance, Volume, Attachment, or tuples of groups] --> S
//!     L[Plane contacts with friction] --> S
//!     B[Budget: substeps it can afford] --> S
//!     S --> R[StepReport]
//! ```
//!
//! - [`Particles`]: the borrowed state.
//! - [`constraint`]: the [`Constraint`] trait, the built-in [`Distance`], [`Volume`] and
//!   [`Attachment`], and [`Group`] and [`ConstraintSet`] to combine them without dynamic
//!   dispatch.
//! - [`Plane`]: static contact half-spaces with Coulomb friction.
//! - [`Xpbd`]: the substepping solver, which degrades to fewer substeps under a tight
//!   budget instead of overrunning it.
//!
//! The crate is a separate dynamics backend, not a material of `femto-dynamics`: the two
//! share the scalar type, the error type and the budget contract, nothing else.
//!
//! # Examples
//!
//! A pendulum of one rigid link, released horizontally:
//!
//! ```
//! use femto_xpbd::{ConstraintSet, Distance, Group, Particles, Xpbd, XpbdConfig};
//! use temper_core::Budget;
//!
//! let mut positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
//! let mut previous = [[0.0; 3]; 2];
//! let mut velocities = [[0.0; 3]; 2];
//! let inverse_masses = [0.0, 1.0]; // the pivot is fixed
//! let mut particles = Particles::new(&mut positions, &mut previous, &mut velocities, &inverse_masses)?;
//!
//! let links = [Distance::new(0, 1, 1.0, 0.0)];
//! let mut lambdas = [0.0];
//! let mut constraints = Group::new(&links, &mut lambdas)?;
//!
//! let solver = Xpbd::new(XpbdConfig::new())?;
//!
//! for _ in 0..60 {
//!     solver.step(&mut particles, &mut constraints, &[], 1.0 / 60.0, &mut Budget::Steps(10))?;
//! }
//!
//! let bob: [f64; 3] = particles.positions()[1];
//! let length = (bob[0] * bob[0] + bob[1] * bob[1] + bob[2] * bob[2]).sqrt();
//! assert!((length - 1.0).abs() < 1e-3);
//! # Ok::<(), femto_core::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod collision;
pub mod constraint;
mod particles;
mod solver;
mod vector;

pub use collision::Plane;
pub use constraint::{Attachment, Constraint, ConstraintSet, Distance, Group, Volume};
pub use femto_core::Error;
pub use particles::Particles;
pub use solver::{StepReport, Xpbd, XpbdConfig};
pub use vector::Vec3;
