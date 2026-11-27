//! Property tests for the problem contract: incremental energy against the full oracle.

use embedded_fixed::{
    CONFLICT_MASK, CONFLICT_PAIRS, LOAD, Reassign, SLOTS, TASKS, Timetable, UniformReassign,
    XorShift32,
};
use proptest::prelude::{Strategy, any, prop_assert, prop_assert_eq, proptest};
use temper_san::contract::delta_residual;
use temper_san::{Annealer, FixedGeometric, Proposal, ReversibleProblem};

/// Returns a proptest strategy for arbitrary valid assignments.
fn assignments() -> impl Strategy<Value = [u8; TASKS]> {
    proptest::array::uniform24(0_u8..4)
}

/// Returns a proptest strategy for arbitrary valid moves.
fn reassigns() -> impl Strategy<Value = Reassign> {
    (0_u8..24, 0_u8..4).prop_map(|(task, to)| Reassign { task, to })
}

/// Returns `true` if the caches of `timetable` equal those of one rebuilt from scratch.
fn caches_are_fresh(timetable: &Timetable<'_>) -> bool {
    let mut copy = *timetable.assignment();
    let rebuilt = Timetable::from_assignment(&mut copy).expect("slots are valid");

    *timetable == rebuilt
}

proptest! {
    /// The cached delta equals the difference of two full recomputations, exactly.
    #[test]
    fn delta_matches_the_full_energy_oracle(mut slots in assignments(), mv in reassigns()) {
        let mut timetable = Timetable::from_assignment(&mut slots).expect("slots are valid");
        let before = timetable.full_energy();
        let predicted = timetable.delta(&mv);

        prop_assert_eq!(delta_residual(&mut timetable, &mv), 0);

        let _undo = timetable.apply(&mv, predicted);

        prop_assert_eq!(timetable.full_energy() - before, predicted);
    }

    /// Applying a move keeps the caches consistent, and undoing it restores everything.
    #[test]
    fn apply_keeps_caches_fresh_and_undo_restores(mut slots in assignments(), mv in reassigns()) {
        let original = slots;
        let mut timetable = Timetable::from_assignment(&mut slots).expect("slots are valid");

        let undo = timetable.apply(&mv, timetable.delta(&mv));
        prop_assert!(caches_are_fresh(&timetable));

        timetable.undo(undo);
        prop_assert!(caches_are_fresh(&timetable));
        prop_assert_eq!(timetable.assignment(), &original);
    }

    /// A long random walk of applied moves never lets the caches drift from the assignment.
    #[test]
    fn caches_survive_a_random_walk(mut slots in assignments(), seed in any::<u32>()) {
        let mut timetable = Timetable::from_assignment(&mut slots).expect("slots are valid");
        let mut rng = XorShift32::new(seed);
        let mut energy = timetable.full_energy();

        for _ in 0..256 {
            let mv = UniformReassign.propose(&timetable, &mut rng);
            let delta = timetable.delta(&mv);
            energy += delta;
            let _undo = timetable.apply(&mv, delta);
        }

        prop_assert!(caches_are_fresh(&timetable));
        prop_assert_eq!(timetable.full_energy(), energy);
    }

    /// Restoring a checkpoint brings back the assignment together with matching caches.
    ///
    /// Goes through the annealer, which is how snapshot storage is handed over in practice.
    #[test]
    fn snapshot_round_trips(mut slots in assignments(), mut other in assignments()) {
        let expected = slots;
        let mut storage = [0; TASKS];
        let schedule = FixedGeometric::from_f64(1.0, 0.5).expect("valid schedule");

        let saved = Timetable::from_assignment(&mut slots).expect("slots are valid");
        let mut annealer =
            Annealer::with_checkpoint(schedule, &saved, &mut storage).expect("finite energy");
        prop_assert_eq!(annealer.best_snapshot(), &expected);

        let mut timetable = Timetable::from_assignment(&mut other).expect("slots are valid");
        annealer.restore_best(&mut timetable);

        prop_assert_eq!(timetable.assignment(), &expected);
        prop_assert!(caches_are_fresh(&timetable));
    }

    /// The proposal only produces moves that are valid for every state.
    #[test]
    fn proposals_stay_in_range(seed in any::<u32>()) {
        let mut slots = [0; TASKS];
        let timetable = Timetable::stacked(&mut slots);
        let mut rng = XorShift32::new(seed);

        for _ in 0..256 {
            let mv = UniformReassign.propose(&timetable, &mut rng);

            prop_assert!(usize::from(mv.task) < TASKS);
            prop_assert!(usize::from(mv.to) < SLOTS);
        }
    }
}

/// An out-of-range slot in the buffer is refused instead of corrupting the caches.
#[test]
fn invalid_assignment_is_refused() {
    let mut slots = [0; TASKS];
    slots[7] = 4;

    assert!(Timetable::from_assignment(&mut slots).is_none());
}

/// The instance is what the documentation says: loads sum to 112, masks mirror the pairs.
#[test]
fn instance_data_is_consistent() {
    let total: u32 = LOAD.iter().map(|&load| u32::from(load)).sum();
    let mask_bits: u32 = CONFLICT_MASK.iter().map(|mask| mask.count_ones()).sum();

    assert_eq!(total, 112);
    assert_eq!(mask_bits, 2 * 29);

    for (task, mask) in CONFLICT_MASK.iter().enumerate() {
        assert_eq!(mask & (1 << task), 0, "task {task} conflicts with itself");
    }

    for &(first, second) in &CONFLICT_PAIRS {
        assert_ne!(CONFLICT_MASK[usize::from(first)] & (1 << second), 0);
        assert_ne!(CONFLICT_MASK[usize::from(second)] & (1 << first), 0);
    }
}
