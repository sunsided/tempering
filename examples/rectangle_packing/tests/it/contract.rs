//! The incremental evaluation and the caches, checked against the full-energy oracle.

use proptest::prelude::{any, prop_assert, prop_assert_eq, proptest};
use rectangle_packing::{Atlas, SplitMix64};
use temper_san::ReversibleProblem;
use temper_san::contract::{delta_residual, undo_restores};

use crate::strategies::{atlases, kernel_moves, moves};

proptest! {
    /// The incremental delta equals the difference of two full evaluations, exactly.
    #[test]
    fn delta_equals_full_energy_difference(mut atlas in atlases(), mv in moves()) {
        prop_assert_eq!(delta_residual(&mut atlas, &mv).to_bits(), 0.0_f64.to_bits());
    }

    /// Each term of the delta, not just the weighted sum, matches the oracle.
    #[test]
    fn delta_terms_match_the_oracle_term_by_term(mut atlas in atlases(), mv in moves()) {
        let before = atlas.terms();
        let delta = atlas.delta_terms(&mv);

        let _undo = atlas.apply(&mv, atlas.evaluate(&mv).delta);
        let after = atlas.terms();

        prop_assert_eq!(before.overlap.checked_add_signed(delta.overlap), Some(after.overlap));
        prop_assert_eq!(before.overflow.checked_add_signed(delta.overflow), Some(after.overflow));
        prop_assert_eq!(
            before.bounding_area.checked_add_signed(delta.bounding_area),
            Some(after.bounding_area)
        );
    }

    /// Applying a move and undoing it restores the state, caches included.
    #[test]
    fn apply_then_undo_restores_the_state(mut atlas in atlases(), mv in moves()) {
        prop_assert!(undo_restores(&mut atlas, &mv));
    }

    /// Evaluating a move does not change the layout.
    #[test]
    fn evaluation_is_pure(atlas in atlases(), mv in moves()) {
        let original = atlas.clone();

        let _evaluation = atlas.evaluate(&mv);

        prop_assert_eq!(atlas, original);
    }

    /// After any sequence of moves the grid and the edge trackers match a rebuild, and every
    /// delta along the way was exact.
    #[test]
    fn caches_stay_consistent_over_move_sequences(
        mut atlas in atlases(),
        moves in proptest::collection::vec(moves(), 0..48),
    ) {
        let mut tracked = atlas.energy();

        for mv in &moves {
            let delta = atlas.evaluate(mv).delta;
            tracked += delta;
            let _undo = atlas.apply(mv, delta);
        }

        prop_assert!(atlas.caches_are_consistent());
        prop_assert_eq!(tracked.to_bits(), atlas.energy().to_bits());
    }

    /// Undo tokens consumed in reverse order unwind a whole sequence of moves.
    #[test]
    fn undo_unwinds_sequences_in_reverse(
        mut atlas in atlases(),
        moves in proptest::collection::vec(moves(), 0..32),
    ) {
        let original = atlas.clone();
        let undos: Vec<_> = moves.iter().map(|mv| atlas.apply(mv, atlas.evaluate(mv).delta)).collect();

        for undo in undos.into_iter().rev() {
            atlas.undo(undo);
        }

        prop_assert_eq!(atlas, original);
    }

    /// Restoring a snapshot brings back the placements and rebuilds identical caches.
    #[test]
    fn snapshot_round_trip_restores_caches(
        mut atlas in atlases(),
        moves in proptest::collection::vec(moves(), 1..16),
    ) {
        use temper_san::Snapshot;

        let original = atlas.clone();
        let mut saved = *atlas.placements();
        atlas.snapshot_into(&mut saved);

        for mv in &moves {
            let _undo = atlas.apply(mv, atlas.evaluate(mv).delta);
        }

        atlas.restore_from(&saved);

        prop_assert_eq!(atlas, original);
    }

    /// The moves the kernel itself proposes are exact too, for any seed.
    #[test]
    fn kernel_moves_have_zero_residual(seed in any::<u64>()) {
        let mut rng = SplitMix64::new(seed);
        let mut atlas = Atlas::scattered(&mut rng);

        for mv in kernel_moves(&atlas, &mut rng, 64) {
            prop_assert_eq!(delta_residual(&mut atlas, &mv).to_bits(), 0.0_f64.to_bits());
            let _undo = atlas.apply(&mv, atlas.evaluate(&mv).delta);
        }
    }
}
