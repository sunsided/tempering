//! Tabu search solves a scrambled tour on a circle with 2-opt.

use temper_san::Budget;
use temper_san::methods::TabuSearch;
use temper_san::moves::{Reversals, TourMove};
use temper_san::rng::Xoshiro256PlusPlus;

use crate::problems::Ring;

/// The key of a 2-opt move: the move itself, which is its own inverse.
pub fn key(mv: &TourMove) -> TourMove {
    *mv
}

/// The optimal tour is found, and tabu moves are kept out of the walk.
#[test]
fn finds_the_optimal_tour() {
    let mut ring = Ring::scrambled();
    let mut random = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut search = TabuSearch::<_, _, 7>::new(20, key, &ring)
        .unwrap()
        .with_iteration_limit(200);

    search
        .advance(
            &mut ring,
            &mut Reversals,
            &mut random,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    let state = search.state();
    assert!(
        (state.best_energy - Ring::optimum()).abs() < 1e-9,
        "{state:?}"
    );
    assert_eq!(state.iterations, 200);
    assert_eq!(state.candidates, 200 * 20);
    assert!(state.moves > 150);
}

/// Without a memory, tabu search is a steepest-descent over sampled candidates that also
/// makes worsening moves; it still moves on every iteration.
#[test]
fn memoryless_search_moves_every_iteration() {
    let mut ring = Ring::scrambled();
    let mut random = Xoshiro256PlusPlus::seed_from_u64(6);
    let mut search = TabuSearch::<_, _, 0>::new(5, key, &ring)
        .unwrap()
        .with_iteration_limit(50);

    search
        .advance(
            &mut ring,
            &mut Reversals,
            &mut random,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    assert_eq!(search.state().moves, 50);
    assert_eq!(search.state().aspirations, 0);
}
