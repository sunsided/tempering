//! Browser demo: the texture atlas of the `rectangle_packing` example, annealed live.
//!
//! The Rust side is a small API over [`atlas_session::Run`] that JavaScript calls once per
//! animation frame; the page in `www/` draws the layouts on a canvas and shows the HUD.
//! Nothing here touches the DOM, reads a clock or depends on a browser API: the page
//! measures how long a frame took and hands the time back, so the same code is tested
//! natively.
//!
//! - [`Demo`]: the engine-neutral core: a run, a [`Pacer`](temper_san::live::Pacer) and the
//!   figures of the last frame.
//! - [`AtlasDemo`]: the `wasm-bindgen` wrapper exported to JavaScript.
//!
//! Build the page with `demos/build-web.sh web-atlas` and serve `demos/web-atlas/www/`.

#![forbid(unsafe_code)]

mod bindings;
mod demo;

pub use bindings::AtlasDemo;
pub use demo::{Demo, RECT_FIELDS, RECT_OVERFLOWING, RECT_OVERLAPPING, RECT_ROTATED};
