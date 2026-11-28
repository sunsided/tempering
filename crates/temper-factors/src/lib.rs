//! Factor-graph energies for [`temper_san`]: an objective written as a sum of local terms.
//!
//! Many optimization problems have an energy of the form
//!
//! ```text
//! E(x) = Σ_f E_f(x restricted to the variables of f)
//! ```
//!
//! where every term, or *factor*, looks at a few variables only: an edge of a graph to
//! color, a pair of rooms that must not overlap, a spin and its neighbors, a task and the
//! machine it runs on. Changing one variable changes only the factors that mention it.
//!
//! Writing that delta evaluation by hand for each problem is where annealing bugs come
//! from. This crate derives it from the structure instead:
//!
//! - [`Factor`]: one term of the sum. It names the variables it reads and computes its
//!   energy from a [`View`] of the variable values.
//! - [`Incidence`]: the index from each variable to the factors that mention it, built once
//!   into caller-provided buffers.
//! - [`FactorGraph`]: variables, factors and incidence together. It implements
//!   [`ReversibleProblem`](temper_san::ReversibleProblem) with [`Change`] as its move, so the
//!   [`Annealer`](temper_san::Annealer) and
//!   [`ParallelTempering`](temper_san::ParallelTempering) run on it as they are. Evaluating a
//!   move visits the affected factors and nothing else, and reports their number as work.
//! - [`AssignFrom`] and [`SwapTwo`]: ready-made symmetric proposals.
//! - [`Weighted`]: scales a factor, for the `w_f` of a weighted sum.
//!
//! The energy type is whatever the factors return: `f32`, `f64`, `i32`, `i64` or a
//! [`Lexicographic`](temper_san::Lexicographic) energy with hard levels above soft ones.
//!
//! The crate is `#![no_std]`, never allocates and contains no `unsafe` code. Variables,
//! factors and the incidence index all live in memory the caller provides.
//!
//! # Examples
//!
//! Coloring a cycle of five nodes with three colors. Each edge is a factor that costs one
//! unit if its two ends share a color.
//!
//! ```
//! use temper_factors::{AssignFrom, Factor, FactorGraph, Incidence, View};
//! use temper_san::rng::Xoshiro256PlusPlus;
//! use temper_san::{Annealer, Budget, FixedGeometric, Symmetric};
//!
//! /// An edge between two nodes; costs 1 if they have the same color.
//! struct Edge([usize; 2]);
//!
//! impl Factor<u8> for Edge {
//!     type Energy = i32;
//!
//!     fn scope(&self) -> &[usize] {
//!         &self.0
//!     }
//!
//!     fn energy(&self, colors: &View<'_, u8>) -> i32 {
//!         i32::from(colors.get(self.0[0]) == colors.get(self.0[1]))
//!     }
//! }
//!
//! let edges = [Edge([0, 1]), Edge([1, 2]), Edge([2, 3]), Edge([3, 4]), Edge([4, 0])];
//! let mut colors = [0_u8; 5];
//!
//! // The index needs one offset per node plus one, and one entry per edge end.
//! let mut offsets = [0_u32; 6];
//! let mut entries = [0_u32; 10];
//! let incidence = Incidence::build(&edges, colors.len(), &mut offsets, &mut entries)?;
//! let mut graph = FactorGraph::new(&mut colors, &edges, incidence)?;
//!
//! let palette = [0_u8, 1, 2];
//! let mut proposal = Symmetric(AssignFrom::new(&palette)?);
//! let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
//! let cooling = FixedGeometric::from_f64(2.0, 0.99)?;
//! let mut annealer = Annealer::new(cooling, &graph)?;
//!
//! annealer.advance(&mut graph, &mut proposal, &mut rng, &mut Budget::Steps(2_000))?;
//!
//! assert_eq!(annealer.state().best_energy, 0);
//! # Ok::<(), temper_san::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod change;
mod factor;
mod graph;
mod incidence;
#[cfg(kani)]
mod proofs;
mod proposals;
mod view;

pub use change::Change;
pub use factor::{Factor, Weighted};
pub use graph::FactorGraph;
pub use incidence::Incidence;
pub use proposals::{AssignFrom, SwapTwo};
pub use view::View;
