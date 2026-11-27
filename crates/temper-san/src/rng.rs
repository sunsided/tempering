//! Small random number generators with a portable, documented output stream.
//!
//! The annealer takes any [`rand_core::Rng`]. For a run that must be reproducible across
//! machines, compilers and library versions, the generator has to be *named*: its output
//! must be defined by an algorithm, not by whatever a convenience type happens to select on
//! the current target. The generators in this module are such algorithms. They are written
//! with integer operations of a fixed width only, hold their state inline and never
//! allocate.
//!
//! | Generator | State | Native output | Use it for |
//! |---|---|---|---|
//! | [`Xoshiro256PlusPlus`] | 32 bytes | 64 bits | desktop, WebAssembly, 64-bit targets |
//! | [`Xoshiro128PlusPlus`] | 16 bytes | 32 bits | microcontrollers and other 32-bit targets |
//! | [`SplitMix64`] | 8 bytes | 64 bits | seeding, and tests |
//!
//! None of them is cryptographically secure. Do not use them where unpredictability
//! matters.
//!
//! # Independent streams
//!
//! Both xoshiro generators offer `jump`, which advances the state by a fixed, very large
//! number of draws. Cloning a generator and jumping the clone yields a stream that does not
//! overlap the original for any practical run length, which is how several replicas or
//! threads get one stream each from a single seed.
//!
//! # Examples
//!
//! ```
//! use rand_core::Rng;
//! use temper_san::rng::Xoshiro256PlusPlus;
//!
//! let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
//! let mut replay = Xoshiro256PlusPlus::seed_from_u64(7);
//!
//! assert_eq!(rng.next_u64(), replay.next_u64());
//!
//! // A second stream for a second replica.
//! let mut other = rng.clone();
//! other.jump();
//! assert_ne!(rng.next_u64(), other.next_u64());
//! ```

#[cfg(feature = "serde")]
mod persist;
mod splitmix;
mod xoshiro128;
mod xoshiro256;

pub use splitmix::SplitMix64;
pub use xoshiro128::Xoshiro128PlusPlus;
pub use xoshiro256::Xoshiro256PlusPlus;
