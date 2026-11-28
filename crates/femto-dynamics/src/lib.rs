//! Nonlinear solid dynamics for the `femto` finite element stack, without allocation.
//!
//! ```mermaid
//! flowchart TD
//!     M[material: Corotational, StableNeoHookean, SaintVenantKirchhoff] --> B[ElasticBody on a Tet4 MeshView]
//!     B --> O[Objective: energy, gradient, Hessian action]
//!     O --> T[TimeStep: implicit Euler or Newmark incremental potential]
//!     O --> N[Newton with CG and backtracking line search]
//!     T --> N
//!     N --> I[Integrator::advance, budgeted]
//!     B --> X[Explicit: symplectic Euler, velocity Verlet]
//! ```
//!
//! - [`tensor`]: 3 x 3 tensor algebra and the polar decomposition.
//! - [`material`]: the [`Hyperelastic`](material::Hyperelastic) trait with the
//!   [`Corotational`](material::Corotational),
//!   [`StableNeoHookean`](material::StableNeoHookean) and
//!   [`SaintVenantKirchhoff`](material::SaintVenantKirchhoff) models.
//! - [`ElasticBody`]: the elastic energy of a tetrahedral mesh, its gradient (the internal
//!   forces) and its Hessian action, element by element.
//! - [`Objective`]: a scalar function with gradient and Hessian action, the interface
//!   between problems and the [`Newton`] solver.
//! - [`Newton`]: a resumable Newton-Krylov solver with a backtracking line search.
//! - [`Integrator`]: implicit Euler and Newmark time stepping, each step one minimization.
//! - [`Explicit`]: symplectic Euler and velocity Verlet, one force evaluation per step.
//! - `AsDifferentiable` (feature `gradient`): any [`Objective`] as a
//!   `temper_gradient::Differentiable` function, for finite-difference checks and L-BFGS.
//!
//! Like its siblings the crate is `#![no_std]`, never allocates and contains no `unsafe`
//! code. All state lives in caller-provided slices, and every solver runs against a
//! [`temper_core::Budget`] in units of sweeps over the elements.
//!
//! # Checkpoints
//!
//! With the `serde` feature, [`Newton`], [`Integrator`] and [`Explicit`] (with
//! [`ExplicitScheme`]) implement `Serialize` and `Deserialize`. Saved together with the
//! caller's workspace and motion state, a restored solver continues bit-identically.
//! Reading validates what the constructors validate.

#![no_std]
#![forbid(unsafe_code)]

mod body;
#[cfg(feature = "gradient")]
mod differentiable;
mod explicit;
mod integrator;
pub mod material;
mod newton;
mod objective;
pub mod tensor;
#[cfg(test)]
mod testing;

pub use body::{ElasticBody, gravity_load, lumped_mass};
#[cfg(feature = "gradient")]
pub use differentiable::AsDifferentiable;
pub use explicit::{Explicit, ExplicitScheme};
pub use femto_core::Error;
pub use integrator::{Integrator, Scheme, State};
pub use newton::{Newton, NewtonConfig, NewtonStats, Preconditioning};
pub use objective::{Objective, StaticProblem};
