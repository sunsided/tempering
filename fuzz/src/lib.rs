//! Shared pieces of the fuzz targets in `fuzz_targets/`.
//!
//! Every target takes structured input through [`arbitrary`], drives one part of the public
//! API with it and asserts properties that must hold for *any* input: no panic, no access
//! outside a buffer, no budget overdrawn, and no "valid" result that carries NaN.
//!
//! | Target | Feeds | Asserts |
//! |---|---|---|
//! | `mesh` | malformed connectivity and coordinates | accepted meshes are read in bounds |
//! | `element` | degenerate and extreme simplices | accepted cells have finite geometry |
//! | `csr` | arbitrary CSR arrays, vectors and budgets | accepted matrices are read in bounds; CG stays within budget |
//! | `pattern` | arbitrary connectivity and buffer sizes | built patterns are valid and complete |
//! | `acceptance` | arbitrary energies, temperatures and probabilities | decisions are total and consistent |
//! | `annealer` | arbitrary problems, proposals and budget slices | slicing does not change a run; budgets hold |
//!
//! Run one with `cargo +nightly fuzz run <target>` from the repository root, or all of them
//! for a fixed time with `task fuzz`.

#![forbid(unsafe_code)]

pub mod ring;
pub mod rng;

/// Largest number of nodes, cells or matrix rows a target builds from one input.
///
/// Bugs in index arithmetic show up at single digits; larger inputs only slow the search.
pub const MAX_ITEMS: usize = 24;

/// Returns `values` cut to at most [`MAX_ITEMS`] elements.
#[must_use]
pub fn capped<T>(values: &[T]) -> &[T] {
    &values[..values.len().min(MAX_ITEMS)]
}
