//! Property tests for the reversible-problem contract of the fixture.
//!
//! These double as a template for how a user of the crate tests their own problem.

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use temper_san::ReversibleProblem;
use temper_san::contract::{delta_residual, undo_restores};

use crate::slotting::{reassigns, slottings};

proptest! {
    /// Applying a move and undoing it restores the state, caches included.
    #[test]
    fn apply_then_undo_restores_the_state(mut problem in slottings(), mv in reassigns()) {
        prop_assert!(undo_restores(&mut problem, &mv));
    }

    /// The incremental delta equals the difference of two full evaluations, exactly.
    #[test]
    fn delta_equals_full_energy_difference(mut problem in slottings(), mv in reassigns()) {
        let before = problem.energy();
        let predicted = problem.evaluate(&mv).delta;

        let _undo = problem.apply(&mv, predicted);
        let after = problem.energy();

        prop_assert_eq!((after - before).to_bits(), predicted.to_bits());
    }

    /// The contract helper agrees: the residual is exactly zero and the state is restored.
    #[test]
    fn delta_residual_is_zero(mut problem in slottings(), mv in reassigns()) {
        let original = problem.clone();

        prop_assert_eq!(delta_residual(&mut problem, &mv).to_bits(), 0.0_f64.to_bits());
        prop_assert_eq!(problem, original);
    }

    /// After any sequence of moves the load cache still matches a full recomputation.
    #[test]
    fn cache_stays_consistent_over_move_sequences(
        mut problem in slottings(),
        moves in proptest::collection::vec(reassigns(), 0..64),
    ) {
        for mv in &moves {
            let _undo = problem.apply(mv, problem.delta(*mv));
        }

        prop_assert_eq!(problem.cached_energy().to_bits(), problem.energy().to_bits());
    }

    /// Undo tokens consumed in reverse order unwind a whole sequence of moves.
    #[test]
    fn undo_unwinds_sequences_in_reverse(
        mut problem in slottings(),
        moves in proptest::collection::vec(reassigns(), 0..32),
    ) {
        let original = problem.clone();
        let mut undos = Vec::with_capacity(moves.len());

        for mv in &moves {
            undos.push(problem.apply(mv, problem.delta(*mv)));
        }

        while let Some(undo) = undos.pop() {
            problem.undo(undo);
        }

        prop_assert_eq!(problem, original);
    }
}
