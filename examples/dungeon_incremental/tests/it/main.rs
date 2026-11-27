//! Integration tests for the dungeon example, compiled as a single test binary.
//!
//! - [`oracle`]: the full-energy oracle against layouts whose energy is known by hand.
//! - [`equivalence`]: incremental deltas, caches and undo against the oracle.
//! - [`determinism`]: golden-seed traces and independence from budget slicing.
//! - [`outcome`]: valid layouts within the default budget, without heap allocation.

mod determinism;
mod equivalence;
mod oracle;
mod outcome;
