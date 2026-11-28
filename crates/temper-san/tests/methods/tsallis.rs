//! Generalized simulated annealing finds the global minimum of the Rastrigin function.

use temper_san::methods::{Tsallis, TsallisSchedule, TsallisVisit};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Budget, Symmetric};

use crate::problems::Rastrigin;

/// Bounds of the usual Rastrigin domain.
const BOUNDS: [(f64, f64); 2] = [(-5.12, 5.12); 2];

/// From a corner of the domain, GSA ends in the basin of the global minimum.
#[test]
fn finds_the_global_basin() {
    let mut successes = 0;

    for seed in 0..10 {
        let mut point = Rastrigin([4.5, -4.5]);
        let schedule = TsallisSchedule::new(5230.0, 2.62).unwrap();
        let mut visit = Symmetric(TsallisVisit::new(2.62, &BOUNDS, 5230.0).unwrap());
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut annealer = Annealer::new(schedule, &point)
            .unwrap()
            .with_acceptance(Tsallis::new(-5.0).unwrap())
            .with_step_limit(5_000);

        annealer
            .advance(&mut point, &mut visit, &mut rng, &mut Budget::Steps(5_000))
            .unwrap();

        successes += usize::from(annealer.state().best_energy < 1.0);
    }

    assert!(
        successes >= 8,
        "{successes} of 10 seeds reached the global basin"
    );
}
