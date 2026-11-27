//! The transactional contract of `temper-san`, checked on the bridge.

use temper_san::contract::{rollback_restores, trial_residual};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Proposal, TransactionalProblem};
use truss_bridge::moves::Redesign;

use crate::{ground, scramble};

/// Number of random designs each check visits.
const DESIGNS: u64 = 6;

/// Number of moves tried on each design.
const MOVES: u32 = 40;

/// Rolling back any proposed move on scrambled designs restores the bridge.
#[test]
fn rollback_restores_design_and_analysis() {
    for seed in 0..DESIGNS {
        let mut bridge = ground();
        scramble(&mut bridge, 200, seed);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(100 + seed);

        for _ in 0..MOVES {
            let mv = Redesign.propose(&bridge, &mut rng);

            assert!(rollback_restores(&mut bridge, &mv), "seed {seed}, {mv:?}");
        }
    }
}

/// The delta of a trial is exactly the energy after commit minus the energy before.
#[test]
fn reported_delta_is_the_exact_energy_difference() {
    for seed in 0..DESIGNS {
        let mut bridge = ground();
        scramble(&mut bridge, 200, seed);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(200 + seed);

        for _ in 0..MOVES {
            let mv = Redesign.propose(&bridge, &mut rng);
            let residual = trial_residual(&mut bridge.clone(), &mv);

            // Energies are evaluated, not accumulated: the difference is exact.
            assert_eq!(residual.to_bits(), 0.0_f64.to_bits(), "seed {seed}, {mv:?}");
        }
    }
}

/// After many commits, the cached energy equals a fresh analysis to the last bit.
#[test]
fn cached_energy_matches_a_fresh_analysis_bit_for_bit() {
    for seed in 0..DESIGNS {
        let mut bridge = ground();
        scramble(&mut bridge, 300, seed);

        let cached = TransactionalProblem::energy(&bridge);
        let fresh = bridge.recomputed_energy().unwrap();

        assert_eq!(cached.to_bits(), fresh.to_bits(), "seed {seed}");
    }
}

/// The work units of a trial are the operator applications of its solve.
#[test]
fn work_reported_is_the_solver_work() {
    let mut bridge = ground();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);

    for _ in 0..50 {
        let before = *bridge.effort();
        let mv = Redesign.propose(&bridge, &mut rng);
        let (trial, evaluation) = bridge.begin(&mv);
        let applications = bridge.effort().applications - before.applications;

        assert_eq!(evaluation.work_units, applications.max(1));
        bridge.rollback(trial);
    }
}
