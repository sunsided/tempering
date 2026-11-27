//! Integration tests for `temper-san`, compiled as a single test binary.
//!
//! All tests share one fixture, [`slotting::Slotting`], whose energies are integer-valued so
//! that incremental and full evaluation can be compared exactly.

mod apply_first;
mod best;
mod budget;
#[cfg(feature = "serde")]
mod checkpoint;
mod contract;
mod hastings;
mod integer;
mod integer_hastings;
mod lexicographic;
mod methods;
mod observer;
mod replay;
mod resync;
mod rng;
mod slotting;
mod temperature_aware;
mod tempering;
mod trace;
