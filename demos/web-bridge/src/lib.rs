//! Browser demo: the truss bridge of the `truss_bridge` example, annealed live.
//!
//! Simulated annealing changes which members exist, their sections and the joint
//! positions; every candidate is scored by a static `femto` solve. The page in `www/` draws
//! the current structure and a stress overlay with the exaggerated deformed shape, and the
//! HUD of the research report: energy, best energy, temperature, accepted and rejected
//! proposals, FEM iterations and work units per frame.
//!
//! - [`Demo`]: the engine-neutral core, tested natively.
//! - [`BridgeDemo`]: the `wasm-bindgen` wrapper exported to JavaScript.
//!
//! Build the page with `demos/build-web.sh web-bridge` and serve `demos/web-bridge/www/`.

#![forbid(unsafe_code)]

mod bindings;
mod demo;
mod records;

pub use bindings::BridgeDemo;
pub use demo::Demo;
pub use records::{JOINT_FIELDS, LINE_FIELDS, joint_records, line_records};
