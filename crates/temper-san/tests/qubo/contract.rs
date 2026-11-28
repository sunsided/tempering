//! The problem contract of `QuboState`: deltas agree with the model energy, and undo is
//! exact, including the cached fields, for single flips and for moves of up to four
//! variables.

use planning_qubo::Qubo;
use proptest::prelude::*;
use temper_san::contract::{delta_residual, rollback_restores, undo_restores};
use temper_san::qubo::{Model, Move, QuboState};
use temper_san::{ReversibleProblem, Snapshot};

/// The largest number of variables of a generated model.
const MAX_VARIABLES: usize = 8;

/// A QUBO with up to eight variables, an offset and arbitrary small coefficients.
fn qubo() -> impl Strategy<Value = Qubo<i64>> {
    (1..=MAX_VARIABLES).prop_flat_map(|variables| {
        let linear = prop::collection::vec(-50_i64..=50, variables);
        let pairs = prop::collection::vec((0..variables, 0..variables, -50_i64..=50), 0..24);

        (-9_i64..=9, linear, pairs).prop_map(move |(offset, linear, pairs)| {
            let mut qubo = Qubo::new(variables);
            qubo.add_offset(offset);

            for (variable, weight) in linear.into_iter().enumerate() {
                qubo.add_linear(variable, weight);
            }

            for (i, j, weight) in pairs.into_iter().filter(|&(i, j, _)| i != j) {
                qubo.add_quadratic(i, j, weight);
            }

            qubo
        })
    })
}

/// A move of one to four distinct variables below `variables`.
fn change(variables: usize) -> impl Strategy<Value = Move> {
    prop::collection::vec(0..variables, 1..=4).prop_map(|mut picked| {
        picked.sort_unstable();
        picked.dedup();

        Move::of(&picked).expect("at most four distinct variables")
    })
}

/// A QUBO, an assignment of it and a sequence of moves.
fn scenario() -> impl Strategy<Value = (Qubo<i64>, Vec<bool>, Vec<Move>)> {
    qubo().prop_flat_map(|qubo| {
        let variables = qubo.num_variables();
        let bits = prop::collection::vec(any::<bool>(), variables);
        let flips = prop::collection::vec(change(variables), 1..40);

        (Just(qubo), bits, flips)
    })
}

proptest! {
    /// Along any sequence of moves the predicted delta is the energy difference, undo and
    /// rollback restore the state, and the state energy is the energy of the QUBO.
    #[test]
    fn flips_obey_the_problem_contract((qubo, bits, flips) in scenario()) {
        let model = Model::from(&qubo);
        let mut state = QuboState::new(&model);
        state.set_bits(&bits);

        for flip in flips {
            prop_assert_eq!(delta_residual(&mut state, &flip), 0);
            prop_assert!(undo_restores(&mut state, &flip));
            prop_assert!(rollback_restores(&mut state, &flip));

            let delta = state.evaluate(&flip).delta;
            let _undo = state.apply(&flip, delta);

            prop_assert_eq!(ReversibleProblem::energy(&state), qubo.energy(state.bits()));
        }
    }

    /// The cached fields after any sequence of moves are those of a fresh state.
    #[test]
    fn cached_fields_match_a_fresh_state((qubo, bits, flips) in scenario()) {
        let model = Model::from(&qubo);
        let mut state = QuboState::new(&model);
        state.set_bits(&bits);

        for flip in flips {
            let _undo = state.apply(&flip, 0);
        }

        let mut fresh = QuboState::new(&model);
        fresh.set_bits(state.bits());
        prop_assert_eq!(&state, &fresh);

        let mut saved = vec![false; bits.len()];
        state.snapshot_into(&mut saved);
        fresh.clear();
        fresh.restore_from(&saved);
        prop_assert_eq!(&state, &fresh);
    }
}
