//! Integration tests for `temper_san::factors`, compiled as a single test binary.
//!
//! All energies in these tests are integers, so that the delta derived from the graph can be
//! compared exactly with the difference of two full evaluations.

mod coloring;
mod construction;
mod contract;
mod ordering;
mod priorities;
mod terms;
