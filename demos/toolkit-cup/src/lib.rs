//! A cold cup heated by the hot liquid poured into it: transient heat conduction with
//! `femto`, drawn with game-toolkit.
//!
//! The model is a vertical cut through a cup, a two-dimensional section of its wall, its
//! bottom and the liquid inside. Both materials conduct heat; the outside is insulated, so
//! the heat the liquid loses is exactly the heat the cup gains, and both settle at the
//! capacity-weighted mean temperature.
//!
//! ```mermaid
//! flowchart LR
//!     G[geometry: Cup] --> H[heat: Simulation]
//!     H -- backward Euler step --> O[HeatOperator: C / dt + K]
//!     O --> C[ConjugateGradient + Jacobi]
//!     H -- temperatures --> D[main: drawing]
//! ```
//!
//! | Module | Contents |
//! |---|---|
//! | [`geometry`] | the cut through the cup: a triangulated grid with wall and liquid cells |
//! | [`heat`] | the time stepping: capacities, the implicit operator and the solve |
//!
//! Neither crate knows the other: `femto` provides the element kernels and the solver, this
//! crate decides what is wall and what is liquid, and the binary draws the result.

pub mod geometry;
pub mod heat;

pub use geometry::{Cup, Region};
pub use heat::{Simulation, StepStats};
