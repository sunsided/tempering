//! Recorded outcomes of the two reference runs.
//!
//! The host test suite and the firmware compare against the same constants, which is what
//! ties a run on a microcontroller to a run on the development machine. If a change to the
//! proposal, the random number consumption, the schedule or the acceptance rule is
//! intentional, record the new values and call the change out as trace-breaking.
//!
//! The digests were last recorded when the energies became `i32`. The path of both runs did
//! not change with that: all counters are those of the earlier `f32` runs, and folding the
//! energies into the digest as `f32` bit patterns reproduces the earlier digests
//! (`0x382C_BE99` and `0x967E_9276`).

use crate::run::Outcome;

/// Outcome of [`anneal`](crate::anneal) with [`SEED`](crate::SEED) after 512 proposals.
pub const GOLDEN_512: Outcome = Outcome {
    steps: 512,
    final_energy: 3136,
    best_energy: 3136,
    best_step: 416,
    accepted: 251,
    uphill: 40,
    peak_load: 28,
    conflicts: 0,
    digest: 0x9DF9_9CEC,
};

/// Outcome of [`anneal`](crate::anneal) with [`SEED`](crate::SEED) after 1024 proposals.
pub const GOLDEN_1024: Outcome = Outcome {
    steps: 1024,
    final_energy: 3136,
    best_energy: 3136,
    best_step: 416,
    accepted: 370,
    uphill: 42,
    peak_load: 28,
    conflicts: 0,
    digest: 0xC4BB_032F,
};
