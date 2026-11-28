//! One problem, two solvers: width-based search against simulated annealing.
//!
//! A courier delivers packages across a grid town ([`town`]). The same instance is handed
//! to [`width_search`], which plans over actions and states ([`width`]), and to
//! [`tempering`], which optimizes the delivery order ([`annealing`]). Both answers are
//! checked and priced by one plan executor, [`Town::execute`].
//!
//! The two are not rivals. Width-based search finds a valid plan with no cost model and
//! no tuning, but its plans are not short: novelty and the goal count say nothing about
//! distance. Annealing needs a cost and a neighborhood, and in return improves the route a
//! lot. The natural combination, shown in the binary, starts annealing from the order of the
//! width-based plan.
//!
//! As ADR 0001 asks, neither crate knows the other. Run it with
//! `cargo run --release -p width-vs-annealing`.

#![forbid(unsafe_code)]

pub mod annealing;
pub mod town;
pub mod width;

pub use town::Town;
