//! Scheduling 24 tasks into four time slots on a microcontroller, without an allocator.
//!
//! This example shows `temper-sa` where a heap is not available: on a Cortex-M0, with the
//! state and the best-state snapshot in two statically allocated 24-byte buffers.
//!
//! - [`Timetable`] is the problem. It borrows its assignment buffer, maintains per-slot
//!   caches and answers the energy change of a move in constant time.
//! - [`UniformReassign`] proposes moves from one random word each; [`XorShift32`] supplies
//!   the words.
//! - [`anneal`] runs the annealer in ticks of [`TICK_STEPS`] proposals and condenses the run
//!   into an [`Outcome`] with a checksum.
//! - [`GOLDEN_512`] and [`GOLDEN_1024`] are the recorded outcomes. The tests compare against
//!   them on the host, the firmware in `main.rs` compares against them on the target.
//!
//! # Expected outcome
//!
//! Starting with all 24 tasks in slot zero (energy 14400: one slot carrying the whole load of
//! 112, and all 29 conflict pairs violated), the run with the seed [`SEED`] reaches a
//! timetable without conflicts and with a load of exactly 28 in every slot after 416
//! proposals. Its energy of 3136 is the global optimum of this instance, because no
//! timetable can do better than four equal loads and zero conflicts. The 512 and the 1024
//! proposal runs therefore end in the same timetable:
//!
//! | Slot | Load | Tasks |
//! |---|---|---|
//! | 0 | 28 | 2, 6, 8, 13, 19 |
//! | 1 | 28 | 0, 10, 14, 16, 22 |
//! | 2 | 28 | 1, 4, 11, 12, 15, 18, 20 |
//! | 3 | 28 | 3, 5, 7, 9, 17, 21, 23 |
//!
//! `cargo run -p embedded-fixed` prints this table on a development machine.
//!
//! # Determinism across targets
//!
//! Nothing in this example is floating point. Energies are `i32`, the temperature is fixed
//! point, the random number generator is 32-bit integer arithmetic, and the acceptance test
//! of the annealer consists of integer multiplications and a table lookup. A
//! Cortex-M0 without a floating-point unit and a 64-bit host therefore compute the same run
//! by construction, and the
//! firmware links no floating-point routine at all.

#![no_std]
#![forbid(unsafe_code)]

mod digest;
mod golden;
mod proposal;
mod rng;
mod run;
mod tasks;
mod timetable;

pub use digest::Fnv1a;
pub use golden::{GOLDEN_512, GOLDEN_1024};
pub use proposal::UniformReassign;
pub use rng::XorShift32;
pub use run::{Outcome, SCHEDULE, SEED, TICK_STEPS, anneal};
pub use tasks::{CONFLICT_MASK, CONFLICT_PAIRS, CONFLICT_PENALTY, CONFLICTS, LOAD, SLOTS, TASKS};
pub use timetable::{Reassign, Restore, Timetable};
