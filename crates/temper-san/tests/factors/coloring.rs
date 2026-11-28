//! Coloring the Petersen graph: assignments, checkpoints and parallel tempering.

use core::num::NonZeroU32;

use temper_san::factors::{AssignFrom, Change, FactorGraph, Incidence};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, Budget, FixedGeometric, FixedTemperature, ParallelTempering, ReversibleProblem,
    StopReason, Symmetric, fixed_geometric_ladder,
};

use crate::terms::{PETERSEN, PETERSEN_NODES};

/// The three colors of the palette.
const PALETTE: [u8; 3] = [0, 1, 2];

/// Returns `true` if no edge of the Petersen graph joins two nodes of the same color.
fn is_proper(colors: &[u8]) -> bool {
    PETERSEN
        .iter()
        .all(|edge| colors[edge.0[0]] != colors[edge.0[1]])
}

/// Annealing finds a proper coloring from a monochrome start for every one of 50 seeds, and
/// the checkpoint holds it.
#[test]
fn annealing_colors_the_petersen_graph() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();

    for seed in 0..50 {
        let mut colors = [0_u8; PETERSEN_NODES];
        let mut graph = FactorGraph::new(&mut colors, &PETERSEN, incidence).unwrap();
        let mut proposal = Symmetric(AssignFrom::new(&PALETTE).unwrap());
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let cooling = FixedGeometric::from_f64(2.0, 0.995).unwrap();
        let mut annealer =
            Annealer::with_checkpoint(cooling, &graph, [0_u8; PETERSEN_NODES]).unwrap();

        annealer
            .advance(
                &mut graph,
                &mut proposal,
                &mut rng,
                &mut Budget::Steps(3_000),
            )
            .unwrap();
        annealer.restore_best(&mut graph);

        assert_eq!(annealer.state().best_energy, 0, "seed {seed}");
        assert_eq!(graph.energy(), 0, "seed {seed}");
        assert!(is_proper(graph.values()), "seed {seed}");
    }
}

/// A work budget is spent in factor visits: three per proposal on this graph, never more
/// than was granted.
#[test]
fn work_budgets_count_factor_visits() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0_u8; PETERSEN_NODES];
    let mut graph = FactorGraph::new(&mut colors, &PETERSEN, incidence).unwrap();
    let change = Change::Assign {
        variable: 6,
        value: 1,
    };

    assert_eq!(graph.evaluate(&change).work_units, 3);

    let mut proposal = Symmetric(AssignFrom::new(&PALETTE).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8);
    let cooling = FixedGeometric::from_f64(2.0, 0.995).unwrap();
    let mut annealer = Annealer::new(cooling, &graph).unwrap();
    let progress = annealer
        .advance(
            &mut graph,
            &mut proposal,
            &mut rng,
            &mut Budget::WorkUnits(100),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::BudgetExhausted);
    assert_eq!(progress.spent.steps, 33);
    assert_eq!(progress.spent.work_units, 99);
}

/// Parallel tempering runs on factor graphs as on any other problem: four replicas, each
/// over its own values, share the factors and the index.
#[test]
fn parallel_tempering_colors_the_petersen_graph() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [[0_u8; PETERSEN_NODES]; 4];
    let mut replicas = colors
        .each_mut()
        .map(|values| FactorGraph::new(values, &PETERSEN, incidence).unwrap());

    let ladder = fixed_geometric_ladder(
        FixedTemperature::from_f64(0.2).unwrap(),
        FixedTemperature::from_integer(2),
    )
    .unwrap();
    let sweep = NonZeroU32::new(10).unwrap();
    let storage = [[0_u8; PETERSEN_NODES]; 4];
    let mut run = ParallelTempering::with_checkpoints(ladder, sweep, &replicas, storage)
        .unwrap()
        .with_round_limit(100);
    let mut proposals = [Symmetric(AssignFrom::new(&PALETTE).unwrap()); 4];
    let mut rngs = Xoshiro256PlusPlus::seed_from_u64(21).streams::<5>();
    let (swap_rng, lanes) = rngs.split_first_mut().unwrap();
    let lanes: &mut [Xoshiro256PlusPlus; 4] = lanes.try_into().unwrap();

    run.advance(
        &mut replicas,
        &mut proposals,
        lanes,
        swap_rng,
        &mut Budget::Steps(u32::MAX),
    )
    .unwrap();

    assert_eq!(run.best_energy(), 0);
    assert!(is_proper(run.best_snapshot()));
}
