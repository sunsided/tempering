//! The fixed problem instance: task loads and the pairs of tasks that must not share a slot.

/// Number of tasks to schedule.
pub const TASKS: usize = 24;

/// Number of time slots a task can run in.
pub const SLOTS: usize = 4;

/// Energy charged for every conflicting pair that shares a slot.
///
/// Larger than the gain of any single balancing move near the optimum, so the annealer
/// resolves conflicts before it polishes the load.
pub const CONFLICT_PENALTY: i32 = 64;

/// Load of each task in arbitrary units, for example milliseconds of CPU time per period.
///
/// The loads sum to 112, so a perfectly balanced schedule carries 28 per slot.
pub const LOAD: [u8; TASKS] = [
    7, 3, 5, 2, 8, 4, 6, 1, 9, 3, 5, 2, 4, 7, 6, 2, 8, 3, 5, 1, 4, 6, 2, 9,
];

/// Number of conflicting pairs.
pub const CONFLICTS: usize = 29;

/// Pairs of tasks that conflict when they run in the same slot.
///
/// Three groups of four tasks each share a peripheral (every pair within a group conflicts, so
/// a group has to spread over all four slots), three chains model tasks that must not run
/// back to back, and two more pairs link the groups.
pub const CONFLICT_PAIRS: [(u8, u8); CONFLICTS] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
    (8, 9),
    (8, 10),
    (8, 11),
    (9, 10),
    (9, 11),
    (10, 11),
    (16, 17),
    (16, 18),
    (16, 19),
    (17, 18),
    (17, 19),
    (18, 19),
    (4, 5),
    (5, 6),
    (6, 7),
    (12, 13),
    (13, 14),
    (14, 15),
    (20, 21),
    (21, 22),
    (22, 23),
    (3, 8),
    (11, 16),
];

/// For each task, the set of tasks it conflicts with; bit `k` stands for task `k`.
///
/// Built from [`CONFLICT_PAIRS`] at compile time. A task never conflicts with itself.
pub const CONFLICT_MASK: [u32; TASKS] = conflict_masks();

/// Turns the pair list into one bit set per task.
const fn conflict_masks() -> [u32; TASKS] {
    let mut masks = [0_u32; TASKS];
    let mut index = 0;

    while index < CONFLICTS {
        let (first, second) = CONFLICT_PAIRS[index];
        masks[first as usize] |= 1 << second;
        masks[second as usize] |= 1 << first;
        index += 1;
    }

    masks
}
