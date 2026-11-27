//! The shared test problem: weighted tasks distributed over time slots.

use proptest::prelude::{Strategy, any};
use rand_core::Rng;
use temper_san::{Evaluation, Proposal, ReversibleProblem, Snapshot};

/// Number of tasks in the fixture.
pub const TASKS: usize = 12;

/// Number of slots a task can be assigned to.
pub const SLOTS: usize = 4;

/// Largest work-unit cost of a single move, see [`Evaluation::work_units`].
pub const MAX_WORK: u64 = 3;

/// Tasks with weights, each assigned to one slot; the energy penalizes load peaks.
///
/// The energy is the sum of squared slot loads, which is minimal when the load is spread
/// evenly. All values are small integers, so `f64` arithmetic on them is exact and tests can
/// compare energies bit for bit.
///
/// The per-slot loads are a cache that `apply` and `undo` maintain. `energy` deliberately
/// ignores that cache and recomputes from the assignment, which makes it an independent
/// oracle for the incremental path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slotting {
    /// Slot index of each task. Every entry is below [`SLOTS`].
    slot_of: [u8; TASKS],
    /// Weight of each task, between 1 and 9.
    weight: [u8; TASKS],
    /// Cached sum of task weights per slot. Always consistent with `slot_of`.
    load: [u32; SLOTS],
}

/// Moves one task to another slot. A move to the task's current slot is a valid no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

impl Slotting {
    /// Creates a slotting from an assignment and weights, and builds the load cache.
    pub fn new(slot_of: [u8; TASKS], weight: [u8; TASKS]) -> Self {
        let mut slotting = Self {
            slot_of,
            weight,
            load: [0; SLOTS],
        };
        slotting.rebuild_load();

        slotting
    }

    /// Creates the worst case: every task in slot zero, with weights cycling through 1 to 5.
    pub fn stacked() -> Self {
        let mut weight = [0; TASKS];

        for (index, entry) in (0_u8..).zip(weight.iter_mut()) {
            *entry = index % 5 + 1;
        }

        Self::new([0; TASKS], weight)
    }

    /// Replaces the whole assignment, as an external edit of the state would.
    pub fn restore_from_assignment(&mut self, slot_of: [u8; TASKS]) {
        self.slot_of = slot_of;
        self.rebuild_load();
    }

    /// Returns the assignment of tasks to slots.
    pub const fn assignment(&self) -> &[u8; TASKS] {
        &self.slot_of
    }

    /// Returns the energy computed from the load cache.
    pub fn cached_energy(&self) -> f64 {
        sum_of_squares(&self.load)
    }

    /// Returns the energy change of `mv` from the load cache, without applying it.
    pub fn delta(&self, mv: Reassign) -> f64 {
        let from = self.slot_of[usize::from(mv.task)];

        if from == mv.to {
            return 0.0;
        }

        let weight = f64::from(self.weight_of(mv.task));
        let source = f64::from(self.load[usize::from(from)]);
        let target = f64::from(self.load[usize::from(mv.to)]);

        2.0 * weight * (target - source + weight)
    }

    /// Returns the weight of `task` as a wide integer.
    fn weight_of(&self, task: u8) -> u32 {
        u32::from(self.weight[usize::from(task)])
    }

    /// Recomputes the load cache from the assignment.
    fn rebuild_load(&mut self) {
        self.load = loads(&self.slot_of, &self.weight);
    }

    /// Moves `task` to slot `to` and keeps the load cache consistent.
    fn relocate(&mut self, task: u8, to: u8) {
        let from = self.slot_of[usize::from(task)];
        let weight = self.weight_of(task);

        self.load[usize::from(from)] -= weight;
        self.load[usize::from(to)] += weight;
        self.slot_of[usize::from(task)] = to;
    }
}

impl ReversibleProblem for Slotting {
    type Move = Reassign;
    type Undo = Restore;
    type Energy = f64;

    fn energy(&self) -> f64 {
        sum_of_squares(&loads(&self.slot_of, &self.weight))
    }

    fn evaluate(&self, mv: &Reassign) -> Evaluation<f64> {
        Evaluation::with_work(self.delta(*mv), u64::from(mv.task) % MAX_WORK + 1)
    }

    fn apply(&mut self, mv: &Reassign, _delta: f64) -> Restore {
        let from = self.slot_of[usize::from(mv.task)];
        self.relocate(mv.task, mv.to);

        Restore {
            task: mv.task,
            from,
        }
    }

    fn undo(&mut self, undo: Restore) {
        self.relocate(undo.task, undo.from);
    }
}

impl Snapshot for Slotting {
    type Snapshot = [u8; TASKS];

    fn snapshot_into(&self, out: &mut [u8; TASKS]) {
        *out = self.slot_of;
    }

    fn restore_from(&mut self, snapshot: &[u8; TASKS]) {
        self.slot_of = *snapshot;
        self.rebuild_load();
    }
}

/// Picks a task and a target slot uniformly and independently. Symmetric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformReassign;

impl Proposal<Slotting> for UniformReassign {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Slotting, rng: &mut R) -> Reassign {
        Reassign {
            task: below(rng, TASKS),
            to: below(rng, SLOTS),
        }
    }
}

/// Returns a proptest strategy for arbitrary valid slottings.
pub fn slottings() -> impl Strategy<Value = Slotting> {
    let slots = proptest::array::uniform12(0_u8..4);
    let weights = proptest::array::uniform12(1_u8..=9);

    (slots, weights).prop_map(|(slot_of, weight)| Slotting::new(slot_of, weight))
}

/// Returns a proptest strategy for arbitrary valid moves.
pub fn reassigns() -> impl Strategy<Value = Reassign> {
    (0_u8..12, 0_u8..4).prop_map(|(task, to)| Reassign { task, to })
}

/// Returns a proptest strategy for random number generator seeds.
pub fn seeds() -> impl Strategy<Value = u64> {
    any::<u64>()
}

/// Draws an index below `bound` from one 32-bit sample.
///
/// The modulo bias is irrelevant for tests; `bound` is tiny compared to 2^32.
fn below<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> u8 {
    let bound = u32::try_from(bound).expect("fixture sizes fit into u32");

    u8::try_from(rng.next_u32() % bound).expect("fixture sizes fit into u8")
}

/// Sums the task weights per slot from scratch.
fn loads(slot_of: &[u8; TASKS], weight: &[u8; TASKS]) -> [u32; SLOTS] {
    let mut load = [0; SLOTS];

    for (slot, weight) in slot_of.iter().zip(weight) {
        load[usize::from(*slot)] += u32::from(*weight);
    }

    load
}

/// Returns the sum of squared loads as an exactly representable float.
fn sum_of_squares(load: &[u32; SLOTS]) -> f64 {
    load.iter().map(|&value| f64::from(value * value)).sum()
}
