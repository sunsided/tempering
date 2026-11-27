//! The random number generator of the tests.

/// The shipped `SplitMix64`: portable, so golden values recorded with it are valid on every
/// target.
pub use temper_san::rng::SplitMix64;
