//! Basin hopping solves a scrambled tour on a circle.

use temper_san::methods::BasinHopping;
use temper_san::methods::basin::Settings;
use temper_san::moves::{Mix, Relocations, Reversals, Swaps};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Budget, Checkpoint};

use crate::problems::{CITIES, Ring};

/// The settings used by the tests.
pub const SETTINGS: Settings<f64> = Settings {
    temperature: 0.2,
    kicks: 2,
    patience: 60,
    max_descent: 400,
};

/// The optimal tour is found and kept in the checkpoint.
#[test]
fn finds_the_optimal_tour() {
    let mut ring = Ring::scrambled();
    let mut random = Xoshiro256PlusPlus::seed_from_u64(3);
    let mut local = Mix::new((Reversals, Relocations), [3, 1]).unwrap();
    let mut hopping =
        BasinHopping::with_tracker(SETTINGS, &ring, [0; CITIES], Checkpoint::new([0; CITIES]))
            .unwrap()
            .with_hop_limit(30);

    hopping
        .advance(
            &mut ring,
            &mut Swaps,
            &mut local,
            &mut random,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    let state = hopping.state();
    assert!(hopping.is_complete());
    assert!(
        (state.best_energy - Ring::optimum()).abs() < 1e-9,
        "{state:?}"
    );

    let mut best = Ring {
        order: *hopping.best().snapshot(),
    };
    assert!((temper_san::ReversibleProblem::energy(&best) - Ring::optimum()).abs() < 1e-9);
    best.order.sort_unstable();
    assert_eq!(
        best.order,
        core::array::from_fn(|i| u8::try_from(i).unwrap())
    );
}

/// A rejected hop returns to the previous minimum: the current energy never rises above
/// the minimum by more than a kick and a descent can.
#[test]
fn rejected_hops_restore_the_minimum() {
    let mut ring = Ring::scrambled();
    let mut random = Xoshiro256PlusPlus::seed_from_u64(4);
    let cold = Settings {
        temperature: 1e-9,
        ..SETTINGS
    };
    let mut hopping = BasinHopping::new(cold, &ring, [0; CITIES])
        .unwrap()
        .with_hop_limit(10);

    hopping
        .advance(
            &mut ring,
            &mut Swaps,
            &mut Reversals,
            &mut random,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    let state = hopping.state();
    assert!(state.accepted_hops <= state.hops);
    assert_eq!(state.energy, state.minimum_energy);
    assert!((temper_san::ReversibleProblem::energy(&ring) - state.energy).abs() < 1e-9);
}
