//! Three scenes for `femto::xpbd`: a rope, a cloth and a soft body.
//!
//! | Scene | Particles | Constraints | Shows |
//! |---|---|---|---|
//! | [`Rope`] | a pinned chain | rigid [`Distance`](femto::xpbd::Distance) links | length conservation, energy |
//! | [`Cloth`] | a square grid pinned at two corners | stretch, shear and bending distances | compliance per constraint type, frame budgets |
//! | [`SoftBody`] | a block of tetrahedra | edge distances and [`Volume`](femto::xpbd::Volume) | contact with friction, volume preservation |
//!
//! Every scene owns its particle state in a [`Body`] and runs frames of 1/60 s with an
//! optional per-frame work budget. The integration tests assert what a game relies on:
//! constraints hold, bodies come to rest on the ground, nothing explodes, and a tight
//! budget costs accuracy rather than time.
//!
//! The library is `#![no_std]` with `alloc`, like `soft_body_tet`: scenes keep their
//! particles and constraints in `Vec`s. `femto::xpbd` itself never allocates.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod body;
pub mod cloth;
mod rope;
mod soft_body;

pub use body::{Body, FrameStats};
pub use cloth::{Cloth, ClothSummary};
pub use rope::{Rope, RopeSummary};
pub use soft_body::{SoftBody, SoftBodySummary};

/// Frame length of every scene, in seconds.
pub const FRAME: f64 = 1.0 / 60.0;
