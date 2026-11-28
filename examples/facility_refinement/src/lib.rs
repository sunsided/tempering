//! Example: a hybrid of annealing and gradient refinement on a facility location problem.
//!
//! [`CUSTOMERS`] customers with demands are scattered over a square map. [`DEPOTS`] depots
//! serve them; every customer is served by exactly one depot, and the cost is the
//! demand-weighted distance from each customer to its depot (a multi-source Weber problem).
//!
//! The problem has a discrete half, which customer goes to which depot, and a continuous
//! half, where the depots stand. Annealing handles both with two kinds of move, reassigning
//! a customer and shifting a depot, but it can only jitter the positions: at a low
//! temperature a random shift almost always makes things worse. With the assignment fixed,
//! though, the cost is a smooth convex function of the positions, and L-BFGS finds its
//! minimum in a few dozen gradient evaluations:
//!
//! ```mermaid
//! flowchart LR
//!     S[sites: seeded customers] --> A[anneal: reassign and shift moves]
//!     A --> B[restore the best layout]
//!     B --> R[refine: L-BFGS on the depot positions, assignment frozen, inside the map]
//!     R --> O[Outcome: annealed vs refined cost]
//! ```
//!
//! - [`sites`]: the deterministic customer set.
//! - [`Placement`]: the state, a `tempering::ReversibleProblem` over both kinds of move and
//!   a `tempering_core::gradient::Parameterized` function of the depot positions, with an analytic
//!   gradient and Hessian-vector product.
//! - [`moves`]: the proposal, whose depot shifts shrink with the temperature.
//! - [`solve`]: the driver that anneals, refines and reports.
//!
//! The library is `#![no_std]` and allocation-free like the crates it uses; only the `refine`
//! binary (feature `std`) prints.

#![no_std]
#![forbid(unsafe_code)]

pub mod moves;
mod placement;
pub mod sites;
pub mod solve;

pub use placement::{Layout, Move, Placement, Undo};

/// Number of customers.
pub const CUSTOMERS: usize = 60;

/// Number of depots.
pub const DEPOTS: usize = 4;

/// Side length of the square map, in kilometres. Customers and depots stay inside
/// `[0, MAP]^2`.
pub const MAP: f64 = 100.0;

/// Smoothing length of the distance, in kilometres: the cost uses
/// `sqrt(d^2 + SMOOTHING^2)` so that it is differentiable when a depot sits on a customer.
pub const SMOOTHING: f64 = 0.01;
