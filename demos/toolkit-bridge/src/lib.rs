//! A steel truss bridge under a moving load, with the stress in every bar and in one joint:
//! two `femto` models drawn with game-toolkit.
//!
//! The bridge is a fixed Pratt truss on the ground structure of
//! [`truss_bridge`](truss_bridge::layout), every bar the same steel profile. A vehicle
//! crosses the deck; each frame the truss is solved for the deck loads plus the vehicle,
//! and every bar reports its axial stress. One joint is picked out: its gusset plate is
//! modelled as a two-dimensional plane-stress continuum, loaded by the bar forces that meet
//! there, which shows where the joint itself is stressed.
//!
//! ```mermaid
//! flowchart LR
//!     V[vehicle position] --> T[traffic: Traffic]
//!     T -- truss solve --> S[bar stresses]
//!     S -- forces at one joint --> G[gusset: Gusset]
//!     G -- plane-stress solve --> P[von Mises field]
//!     S --> D[main: drawing]
//!     P --> D
//! ```
//!
//! | Module | Contents |
//! |---|---|
//! | [`traffic`] | the truss, the vehicle on the deck, bar stresses and the forces at a joint |
//! | [`gusset`] | the plate of one joint: mesh, loads from the bars, plane-stress solve |

pub mod gusset;
pub mod traffic;

pub use gusset::{Gusset, PlateStress};
pub use traffic::{JointLoads, Traffic};
