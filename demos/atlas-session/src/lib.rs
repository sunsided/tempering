//! The texture-atlas run of the `rectangle_packing` example, packaged for live demos.
//!
//! Both the Bevy demo and the browser demo show the same thing: the 64 rectangles of the
//! atlas being annealed a few thousand proposals per frame, with overlapping rectangles
//! highlighted and a HUD of the run's figures. This crate holds everything they share, so
//! that the demos contain drawing code only:
//!
//! - [`Run`]: the annealing session over an [`Atlas`](rectangle_packing::Atlas), built from a seed and a proposal
//!   count by [`Run::new`], and advanced with [`temper_san::live::run_frame`].
//! - [`Layout`]: one rectangle per entry, ready to draw, of either the current or the best
//!   layout, see [`Run::current`] and [`Run::best`].
//! - [`Summary`]: the problem-specific figures beside the generic
//!   [`Telemetry`](temper_san::live::Telemetry): overlap, overflow, bounding box and fill.
//!
//! The crate does not allocate; a layout is a fixed array.

#![no_std]
#![forbid(unsafe_code)]

mod layout;
mod run;

pub use layout::{Layout, Rect};
pub use rectangle_packing::{ATLAS, RECTS};
pub use run::{Run, Summary};
