//! Uncertainty-aware loads on a finite element model with polynomial zonotopes.
//!
//! The stiffness of a cantilever and the two loads on it are only known to lie in
//! intervals. The question is how far the tip can deflect relative to mid-span. Two
//! [`femto::solve`] solves give the unit responses ([`Cantilever`]); [`polyzonotope`] then
//! represents the set of both sensor readings exactly, because the response is a
//! polynomial in the uncertain factors ([`enclosure::sparse_polynomial`]). Plain interval
//! arithmetic loses the correlation between the readings and bounds the relative
//! deflection about twice as wide; sampled full solves check every bound.
//!
//! The mid-span load is a point force on one node. In the continuum its displacement is
//! singular under the load; the sensors sit at mid-height, away from it, and the example
//! compares bounds on one mesh, so this does not matter here.
//!
//! As ADR 0001 asks, neither crate knows the other; this example joins them. Run it with
//! `cargo run -p uncertain-loads`.

#![forbid(unsafe_code)]

pub mod enclosure;
pub mod response;

pub use enclosure::Uncertainty;
pub use response::{Cantilever, Case};
