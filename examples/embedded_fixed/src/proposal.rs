//! The move generator: one task, one slot, one random word.

use rand_core::Rng;
use temper_san::Proposal;

use crate::tasks::TASKS;
use crate::timetable::{Reassign, Timetable};

/// Picks a task and a target slot independently of the current state.
///
/// Consumes exactly one 32-bit sample per proposal: the two lowest bits select the slot, the
/// remaining thirty select the task. Because neither choice looks at the state, proposing a
/// move is exactly as likely as proposing its reverse, which makes the kernel symmetric even
/// though the modulo leaves a bias of below 2^-25 between tasks.
///
/// One in four proposals targets the slot the task is already in. That no-op is accepted with
/// an energy change of zero and keeps the kernel free of state-dependent branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UniformReassign;

impl Proposal<Timetable<'_>> for UniformReassign {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Timetable<'_>, rng: &mut R) -> Reassign {
        /// Number of tasks as the divisor of the task selection.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the task count is a small compile-time constant"
        )]
        const TASK_COUNT: u32 = TASKS as u32;
        let word = rng.next_u32();

        Reassign {
            task: narrow((word >> 2) % TASK_COUNT),
            to: narrow(word & 0b11),
        }
    }
}

/// Returns the low byte of an index that is known to be below 256.
const fn narrow(index: u32) -> u8 {
    index.to_le_bytes()[0]
}
