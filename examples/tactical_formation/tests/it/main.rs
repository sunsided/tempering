//! Tests of the formation example: the fields, the move contract, the quality of an
//! annealed formation, and replay across frame budgets.

use tactical_formation::{Battlefield, Formation, FormationMove, UNITS, WIDTH};
use temper_san::contract::{delta_residual, undo_restores};
use temper_san::moves::{Kernel, Mix, Nudges, Step, Swaps};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Budget, Geometric, Proposal, ReversibleProblem, StopReason, Symmetric};

/// Proposals per annealing run.
const STEPS: u64 = 40_000;

/// The mixture of nudges and swaps the tests anneal with.
fn proposal() -> Mix<(Nudges<'static, f64>, Swaps), 2> {
    let step = Step::new(Kernel::Gaussian, 3.0)
        .unwrap()
        .cooled(20.0, 0.5)
        .unwrap();

    Mix::new(
        (Nudges::new(step).within(0.0, 23.999).unwrap(), Swaps),
        [9, 1],
    )
    .unwrap()
}

/// Anneals a formation with work budgets of `frame` per call; returns the best one.
fn anneal(field: &Battlefield, seed: u64, frame: u64) -> Formation<'_> {
    let mut formation = Formation::new(field);
    let mut proposal = Symmetric(proposal());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let schedule = Geometric::between(20.0, 0.05, STEPS).unwrap();
    let mut annealer = Annealer::with_checkpoint(schedule, &formation, [[0.0; 2]; UNITS])
        .unwrap()
        .with_step_limit(STEPS);

    while annealer
        .advance(
            &mut formation,
            &mut proposal,
            &mut rng,
            &mut Budget::WorkUnits(frame),
        )
        .unwrap()
        .stop
        != StopReason::Completed
    {}

    annealer.restore_best(&mut formation);
    formation
}

/// Tiles next to an enemy see it; a tile walled off from every enemy is safe.
#[test]
fn fields_follow_the_walls() {
    let field = Battlefield::new();
    let [x, y] = field.enemies()[0];
    let beside = Battlefield::tile([x + 1.0, y]);

    assert!(field.sight(beside) >= 1);
    assert!(field.threat(beside) >= 1);
    assert!((0..WIDTH * WIDTH).any(|tile| field.sight(tile) == 0 && !field.is_wall(tile)));
    assert!((0..WIDTH * WIDTH).any(|tile| field.has_cover(tile) && field.threat(tile) > 0));
}

/// Every proposed move has an exact delta and an exact undo.
#[test]
fn moves_keep_the_contract() {
    let field = Battlefield::new();
    let mut formation = Formation::new(&field);
    let mut proposal = proposal();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);

    for _ in 0..3_000 {
        let mv: FormationMove = proposal.propose_at(&formation, 5.0, &mut rng);

        assert!(delta_residual(&mut formation, &mv).abs() < 1e-9);
        assert!(undo_restores(&mut formation, &mv));
        formation.apply(&mv, 0.0);
    }
}

/// Annealed formations leave no shooter blind, no unit in a wall, and few units crowded.
#[test]
fn annealed_formations_are_sound() {
    let field = Battlefield::new();

    for seed in 0..4 {
        let formation = anneal(&field, seed, 100_000);
        let report = formation.report();

        assert_eq!(report.blind_shooters, 0, "seed {seed}: {report:?}");
        assert_eq!(report.in_walls, 0, "seed {seed}: {report:?}");
        assert!(report.crowded_pairs <= 4, "seed {seed}: {report:?}");
        assert!(report.exposure <= 20.0, "seed {seed}: {report:?}");
        assert!(formation.energy() < Formation::new(&field).energy());
    }
}

/// A run in frames of 1 500 work units ends where a run in one call ends, bit for bit.
#[test]
fn frames_do_not_change_the_result() {
    let field = Battlefield::new();
    let whole = anneal(&field, 7, u64::MAX);
    let framed = anneal(&field, 7, 1_500);

    assert_eq!(whole.positions(), framed.positions());
}
