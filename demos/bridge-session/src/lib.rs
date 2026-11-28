//! The `truss_bridge` run, packaged for live demos.
//!
//! The bridge example anneals the topology, sections and joint positions of a truss and
//! scores every candidate with a static `femto` solve. Its own
//! [`Session`](truss_bridge::Session) reports per-frame figures; this crate adapts it to
//! [`tempering::live::Session`], so that the Bevy plugin and the pacer drive it like any other
//! solver, and turns the current and the best design into something to draw:
//!
//! - [`Run`]: the session, with cumulative counters (accepted, rejected, FEM solves and
//!   conjugate gradient iterations) and the analysis of the best design, which the
//!   annealer does not keep.
//! - [`Drawing`]: members as lines with stress, utilization, material and their deformed
//!   positions, plus the joints with supports and loads. See [`Run::current`] and
//!   [`Run::best`].
//! - [`Figures`]: the objective terms and FEM effort for the HUD.
//!
//! ```mermaid
//! flowchart LR
//!     F[frame loop] -- Budget --> R[Run::advance]
//!     R --> S[truss_bridge::Session::frame]
//!     S --> T[Telemetry + FEM counters]
//!     R -- new best --> B[re-solve best design]
//!     T --> H[HUD]
//!     R --> D[Drawing: structure + stress overlay]
//! ```

#![forbid(unsafe_code)]

mod drawing;
mod run;

pub use drawing::{Drawing, Joint, Line};
pub use run::{Figures, Run};
pub use truss_bridge::Settings;
