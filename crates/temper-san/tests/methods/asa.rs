//! Ingber's ASA finds the global minimum of the Rastrigin function and re-anneals.

use temper_san::Budget;
use temper_san::methods::Asa;
use temper_san::methods::asa::{AsaProposal, AsaSchedule, decay_for};
use temper_san::rng::Xoshiro256PlusPlus;

use crate::problems::Rastrigin;

/// Bounds of the usual Rastrigin domain.
pub const BOUNDS: [(f64, f64); 2] = [(-5.12, 5.12); 2];

/// Creates the ASA run used by the tests, over `point`.
pub fn run(point: &Rastrigin) -> Asa<'static, Rastrigin, f64, 2> {
    let exponent = 0.5;
    let parameter_decay = decay_for(1.0, 1e-6, 20_000.0, exponent).unwrap();
    let acceptance_decay = decay_for(100.0, 1e-4, 4_000.0, exponent).unwrap();
    let proposal = AsaProposal::new(&BOUNDS, 1.0, parameter_decay, exponent).unwrap();
    let schedule = AsaSchedule::new(100.0, acceptance_decay, exponent).unwrap();

    Asa::new(schedule, proposal, 500, 1e-4, point)
        .unwrap()
        .with_step_limit(20_000)
}

/// From a corner of the domain, ASA ends in the basin of the global minimum.
#[test]
fn finds_the_global_basin() {
    let mut successes = 0;

    for seed in 0..10 {
        let mut point = Rastrigin([4.5, -4.5]);
        let mut asa = run(&point);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        asa.advance(&mut point, &mut rng, &mut Budget::Steps(u32::MAX))
            .unwrap();

        assert!(asa.is_complete());
        assert_eq!(asa.reanneals(), 39);
        successes += usize::from(asa.annealer().state().best_energy < 1.0);
    }

    assert!(
        successes >= 8,
        "{successes} of 10 seeds reached the global basin"
    );
}
