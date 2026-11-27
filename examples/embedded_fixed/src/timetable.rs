//! The schedule being optimized: which task runs in which slot, with incremental caches.

use temper_sa::{ReversibleProblem, Snapshot};

use crate::tasks::{CONFLICT_MASK, CONFLICT_PAIRS, CONFLICT_PENALTY, LOAD, SLOTS, TASKS};

/// An assignment of every task to one time slot, stored in a buffer the caller provides.
///
/// # Energy
///
/// `energy = Σ load(slot)² + CONFLICT_PENALTY · conflicts`
///
/// The sum of squared slot loads is minimal when the load is spread evenly, so it penalizes
/// peaks; `conflicts` counts the pairs of [`CONFLICT_PAIRS`] that share a slot. Every term is
/// a small integer. The values are handed to the annealer as `f32`, where they and all their
/// sums and differences stay far below 2^24 and are therefore exact.
///
/// # Caches
///
/// The per-slot loads and member sets make [`delta_energy`](ReversibleProblem::delta_energy)
/// a constant-time computation: two loads, two bit-set intersections and two population
/// counts, independent of the number of tasks. [`energy`](ReversibleProblem::energy)
/// deliberately ignores the caches and recomputes from the assignment, which makes it an
/// independent oracle for the incremental path.
#[derive(Debug, PartialEq, Eq)]
pub struct Timetable<'a> {
    /// Slot index of each task, in caller-provided storage. Every entry is below [`SLOTS`].
    slot_of: &'a mut [u8; TASKS],
    /// Cached sum of task loads per slot. Always consistent with `slot_of`.
    load: [u16; SLOTS],
    /// Cached set of tasks per slot; bit `k` stands for task `k`. Consistent with `slot_of`.
    members: [u32; SLOTS],
}

/// Moves one task to a slot.
///
/// A move to the task's current slot is a valid no-op, and so is a move that names a task or
/// slot that does not exist: the timetable ignores it instead of panicking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reassign {
    /// Index of the task to move. Below [`TASKS`].
    pub task: u8,
    /// Slot to move it to. Below [`SLOTS`].
    pub to: u8,
}

/// The inverse of an applied [`Reassign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restore {
    /// Index of the task that was moved.
    task: u8,
    /// Slot the task was in before the move.
    from: u8,
}

impl<'a> Timetable<'a> {
    /// Creates the worst case in `storage`: every task in slot zero.
    ///
    /// The previous contents of `storage` are overwritten.
    #[must_use]
    pub fn stacked(storage: &'a mut [u8; TASKS]) -> Self {
        storage.fill(0);

        Self::adopt(storage)
    }

    /// Creates a timetable from the assignment already present in `storage`.
    ///
    /// Returns `None` if an entry is not a valid slot index.
    #[must_use]
    pub fn from_assignment(storage: &'a mut [u8; TASKS]) -> Option<Self> {
        let valid = storage.iter().all(|&slot| usize::from(slot) < SLOTS);

        valid.then(|| Self::adopt(storage))
    }

    /// Wraps a buffer whose entries are known to be valid slots and builds the caches.
    fn adopt(slot_of: &'a mut [u8; TASKS]) -> Self {
        let mut timetable = Self {
            slot_of,
            load: [0; SLOTS],
            members: [0; SLOTS],
        };
        timetable.rebuild_caches();

        timetable
    }

    /// Returns the slot of every task.
    #[must_use]
    pub const fn assignment(&self) -> &[u8; TASKS] {
        self.slot_of
    }

    /// Returns the summed task load of every slot, from the cache.
    #[must_use]
    pub const fn loads(&self) -> &[u16; SLOTS] {
        &self.load
    }

    /// Returns the highest slot load, the peak the schedule is trying to flatten.
    #[must_use]
    pub fn peak_load(&self) -> u16 {
        self.load.iter().copied().max().unwrap_or(0)
    }

    /// Counts the conflicting pairs that share a slot, from the assignment.
    #[must_use]
    pub fn conflicts(&self) -> u32 {
        let mut count = 0;

        for &(first, second) in &CONFLICT_PAIRS {
            let first = self.slot_of.get(usize::from(first));
            let second = self.slot_of.get(usize::from(second));

            if first.is_some() && first == second {
                count += 1;
            }
        }

        count
    }

    /// Returns the energy as an integer, recomputed from the assignment without any cache.
    ///
    /// This is the full-energy oracle. It visits every task and every conflict pair.
    #[must_use]
    pub fn full_energy(&self) -> i32 {
        let mut load = [0_i32; SLOTS];

        for (&slot, &task_load) in self.slot_of.iter().zip(&LOAD) {
            load[slot_index(slot)] += i32::from(task_load);
        }

        let peaks: i32 = load.iter().map(|value| value * value).sum();
        let conflicts = i32::try_from(self.conflicts()).unwrap_or(i32::MAX);

        peaks + CONFLICT_PENALTY * conflicts
    }

    /// Returns the energy change of `mv` as an integer, using only the caches.
    ///
    /// A move that changes nothing, including one that names a task or slot out of range,
    /// has a delta of zero.
    #[must_use]
    pub fn delta(&self, mv: &Reassign) -> i32 {
        let Some(shift) = self.resolve(mv.task, mv.to) else {
            return 0;
        };

        let balance = i32::from(self.load[shift.to]) - i32::from(self.load[shift.from]);
        let peaks = 2 * i32::from(shift.load) * (balance + i32::from(shift.load));
        let conflicts = self.conflicts_in(shift.conflicts, shift.to)
            - self.conflicts_in(shift.conflicts, shift.from);

        peaks + CONFLICT_PENALTY * conflicts
    }

    /// Looks up everything needed to move `task` to slot `to`, with indices proven in range.
    ///
    /// Returns `None` if the move changes nothing: the task is already in that slot, or the
    /// task or the slot does not exist. Funneling every index through this function is what
    /// lets the compiler drop all bounds checks, and with them the panic machinery, from the
    /// firmware.
    fn resolve(&self, task: u8, to: u8) -> Option<Shift> {
        let task = usize::from(task);
        let to = usize::from(to);
        let from = slot_index(*self.slot_of.get(task)?);

        if to >= SLOTS || to == from {
            return None;
        }

        Some(Shift {
            from,
            to,
            load: *LOAD.get(task)?,
            conflicts: *CONFLICT_MASK.get(task)?,
            bit: 1_u32.checked_shl(u32::try_from(task).ok()?)?,
        })
    }

    /// Counts the tasks in `slot` that are in the conflict set `conflicts`.
    ///
    /// A task is not in its own conflict set, so its own membership does not count.
    fn conflicts_in(&self, conflicts: u32, slot: usize) -> i32 {
        let shared = conflicts & self.members[slot_index_of(slot)];

        // A population count of a `u32` is at most 32.
        i32::try_from(shared.count_ones()).unwrap_or(i32::MAX)
    }

    /// Recomputes the load and member caches from the assignment.
    fn rebuild_caches(&mut self) {
        self.load = [0; SLOTS];
        self.members = [0; SLOTS];

        let mut bit = 1_u32;

        for (&slot, &task_load) in self.slot_of.iter().zip(&LOAD) {
            self.load[slot_index(slot)] += u16::from(task_load);
            self.members[slot_index(slot)] |= bit;
            bit <<= 1;
        }
    }

    /// Moves `task` to slot `to` and keeps both caches consistent.
    ///
    /// Returns the slot the task was in before. A move that changes nothing is skipped.
    fn relocate(&mut self, task: u8, to: u8) -> u8 {
        let Some(shift) = self.resolve(task, to) else {
            return to;
        };

        self.load[shift.from] -= u16::from(shift.load);
        self.members[shift.from] &= !shift.bit;
        self.load[shift.to] += u16::from(shift.load);
        self.members[shift.to] |= shift.bit;

        match self.slot_of.get_mut(usize::from(task)) {
            Some(slot) => core::mem::replace(slot, to),
            None => to,
        }
    }
}

/// A resolved [`Reassign`] that changes the timetable: validated indices and task data.
struct Shift {
    /// Slot the task is in. Below [`SLOTS`].
    from: usize,
    /// Slot the task moves to. Below [`SLOTS`] and different from `from`.
    to: usize,
    /// Load of the task.
    load: u8,
    /// Conflict set of the task, see [`CONFLICT_MASK`].
    conflicts: u32,
    /// The task's bit in a slot's member set.
    bit: u32,
}

/// Returns a stored slot number as an array index that is below [`SLOTS`] by construction.
///
/// Stored slots are always valid, so the reduction never changes a value. It exists to make
/// the range visible to the compiler, which then needs no bounds check.
const fn slot_index(slot: u8) -> usize {
    slot_index_of(slot as usize)
}

/// Reduces an index to the range of slots; a no-op for every valid slot index.
const fn slot_index_of(slot: usize) -> usize {
    slot % SLOTS
}

impl ReversibleProblem for Timetable<'_> {
    type Move = Reassign;
    type Undo = Restore;
    type Energy = f32;

    fn energy(&self) -> f32 {
        exact(self.full_energy())
    }

    fn delta_energy(&self, mv: &Reassign) -> f32 {
        exact(self.delta(mv))
    }

    fn apply(&mut self, mv: &Reassign) -> Restore {
        Restore {
            task: mv.task,
            from: self.relocate(mv.task, mv.to),
        }
    }

    fn undo(&mut self, undo: Restore) {
        let _previous = self.relocate(undo.task, undo.from);
    }
}

impl<'a> Snapshot for Timetable<'a> {
    /// A second caller-provided buffer of the same shape as the state.
    type Snapshot = &'a mut [u8; TASKS];

    #[expect(
        clippy::mut_mut,
        reason = "the trait passes `&mut Self::Snapshot`, and the snapshot is a borrowed buffer"
    )]
    fn snapshot_into(&self, out: &mut &'a mut [u8; TASKS]) {
        **out = *self.slot_of;
    }

    fn restore_from(&mut self, snapshot: &&'a mut [u8; TASKS]) {
        *self.slot_of = **snapshot;
        self.rebuild_caches();
    }
}

/// Converts an integer energy to the `f32` the annealer computes with.
///
/// Energies of this problem stay below 2^16 in magnitude, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    reason = "energies of this instance are far below 2^24 and exactly representable"
)]
const fn exact(energy: i32) -> f32 {
    energy as f32
}
