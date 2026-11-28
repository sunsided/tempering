//! Annealed placements keep every hard rule, the move contract holds, and runs replay.

use maze_zones::{Places, Report, ZONES, ZoneMove, Zones};
use temper_san::contract::{delta_residual, undo_restores};
use temper_san::methods::TabuSearch;
use temper_san::moves::{Mix, Swaps};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Budget, Geometric, Proposal, Symmetric};

use crate::{CELLS, maze};

/// Proposals per annealing run.
const STEPS: u32 = 20_000;

/// Anneals the zones on the maze of `seed` and returns the report of the best placement.
fn anneal(seed: u64) -> (Report, [u16; ZONES]) {
    let maze = maze(seed);
    let mut zones = Zones::new(&maze);
    let mut proposal = Symmetric(Mix::new((Places, Swaps), [3, 1]).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let schedule = Geometric::between(40.0, 0.2, u64::from(STEPS)).unwrap();
    let mut annealer = Annealer::with_checkpoint(schedule, &zones, [0; ZONES])
        .unwrap()
        .with_step_limit(u64::from(STEPS));

    annealer
        .advance(
            &mut zones,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(STEPS),
        )
        .unwrap();
    annealer.restore_best(&mut zones);

    (zones.report(), *zones.cells())
}

/// Every seed ends with a playable level: door on the main path, key in front of it.
#[test]
fn annealing_keeps_the_hard_rules() {
    for seed in 0..8 {
        let (report, cells) = anneal(seed);

        assert_eq!(report.hard_violations, 0, "seed {seed}: {report:?}");
        assert!(report.soft_violations <= 1, "seed {seed}: {report:?}");
        assert!(report.main_path >= 20, "seed {seed}: {report:?}");

        let mut sorted = cells;
        sorted.sort_unstable();
        assert!(
            sorted.windows(2).all(|pair| pair[0] < pair[1]),
            "zones share a cell"
        );
    }
}

/// The same seed gives the same placement.
#[test]
fn runs_replay() {
    assert_eq!(anneal(3), anneal(3));
}

/// Every proposed move has an exact delta and an exact undo.
#[test]
fn moves_keep_the_contract() {
    let maze = maze(4);
    let mut zones = Zones::new(&maze);
    let mut proposal = Mix::new((Places, Swaps), [3, 1]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);

    for _ in 0..2_000 {
        let mv: ZoneMove = proposal.propose(&zones, &mut rng);

        assert!(delta_residual(&mut zones, &mv).abs() < 1e-9);
        assert!(undo_restores(&mut zones, &mv));
        temper_san::ReversibleProblem::apply(&mut zones, &mv, 0.0);
    }
}

/// Tabu search over the same moves finds a playable level too.
#[test]
fn tabu_search_keeps_the_hard_rules() {
    let maze = maze(5);
    let mut zones = Zones::<CELLS>::new(&maze);
    let mut proposal = Mix::new((Places, Swaps), [3, 1]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut search = TabuSearch::<_, _, 6>::new(40, |mv: &ZoneMove| mv.zones(), &zones)
        .unwrap()
        .with_iteration_limit(1_000);

    search
        .advance(
            &mut zones,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    assert_eq!(zones.report().hard_violations, 0, "{:?}", zones.report());
}
