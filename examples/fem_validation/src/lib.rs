//! Validation suite for the `femto` finite element crates.
//!
//! The crate solves problems with known answers through both operator paths, assembled CSR
//! and matrix-free, and measures how far the discrete solution is from the truth:
//!
//! | Module | Problem | What it validates |
//! |---|---|---|
//! | [`patch`] | constant strain on distorted meshes | consistency of every element, assembly and boundary handling |
//! | [`heat`] | Poisson with a manufactured solution | convergence rates of every element in the L2 norm and the energy norm |
//! | [`cantilever`] | end-loaded beam in plane stress | linear elasticity against beam theory |
//!
//! The integration tests in `tests/it` assert the expected behavior. The binaries
//! `heat_tri` and `cantilever` print the refinement tables, or CSV with `--csv`.
//!
//! The library is `#![no_std]` with `alloc`: meshes and solution vectors live in `Vec`s
//! here because a validation harness has no reason to avoid them. The crates under test
//! never allocate.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod cantilever;
pub mod grid;
pub mod heat;
pub mod patch;
pub mod solve;

/// Which realization of the global operator a problem is solved with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Path {
    /// The operator is assembled into a CSR matrix first.
    Assembled,
    /// The operator is applied element by element; no matrix is stored.
    MatrixFree,
}

impl Path {
    /// Both paths, for tests that run every problem twice.
    pub const ALL: [Self; 2] = [Self::Assembled, Self::MatrixFree];

    /// A short lowercase name for tables and CSV output.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Assembled => "assembled",
            Self::MatrixFree => "matrix-free",
        }
    }
}
