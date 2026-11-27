//! Integration tests for the rectangle packing example, compiled as a single test binary.
//!
//! - [`contract`]: the incremental evaluation against the full-energy oracle.
//! - [`golden`]: a fixed seed reproduces a recorded run, however the work is sliced.
//! - [`outcome`]: the result the documentation promises.

mod contract;
mod golden;
mod outcome;
mod strategies;
