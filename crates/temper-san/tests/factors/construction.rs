//! Tests for how a graph is put together and what it refuses.

use temper_san::factors::{AssignFrom, Change, FactorGraph, Incidence, SwapTwo};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Error, Proposal, ReversibleProblem, Snapshot};

use crate::terms::{Edge, PETERSEN, PETERSEN_NODES};

/// A graph refuses an index built for a different number of variables.
#[test]
fn mismatched_variable_count_is_refused() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0_u8; 9];

    assert_eq!(
        FactorGraph::new(&mut colors, &PETERSEN, incidence).err(),
        Some(Error::InvalidParameter)
    );
}

/// A graph refuses an index that refers to factors it was not given.
#[test]
fn index_of_other_factors_is_refused() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0_u8; PETERSEN_NODES];

    assert_eq!(
        FactorGraph::new(&mut colors, &PETERSEN[..14], incidence).err(),
        Some(Error::InvalidParameter)
    );
}

/// A graph without variables is refused, as is a proposal without values to assign.
#[test]
fn empty_parts_are_refused() {
    let edges: [Edge; 0] = [];
    let mut offsets = [0; 1];
    let incidence = Incidence::build(&edges, 0, &mut offsets, &mut []).unwrap();

    assert_eq!(
        FactorGraph::new(&mut [], &edges, incidence).err(),
        Some(Error::InvalidParameter)
    );
    assert_eq!(
        AssignFrom::<u8>::new(&[]).err(),
        Some(Error::InvalidParameter)
    );
}

/// The parts of a graph can be read back, and a subset of the factors can be summed.
#[test]
fn accessors_expose_the_parts() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0_u8; PETERSEN_NODES];
    let graph = FactorGraph::new(&mut colors, &PETERSEN, incidence).unwrap();

    assert_eq!(graph.values(), [0; PETERSEN_NODES]);
    assert_eq!(graph.factors().len(), 15);
    assert_eq!(graph.incidence().factors_of(0), [0, 4, 10]);
    assert_eq!(graph.energy(), 15);
    assert_eq!(graph.energy_where(|edge| edge.0.contains(&0)), 3);
}

/// A snapshot holds the variable values and restoring it brings them back.
#[test]
fn snapshots_round_trip() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0];
    let mut graph = FactorGraph::new(&mut colors, &PETERSEN, incidence).unwrap();
    let mut saved = [9_u8; PETERSEN_NODES];

    graph.snapshot_into(&mut saved);
    let change = Change::Assign {
        variable: 3,
        value: 2,
    };
    let delta = graph.evaluate(&change).delta;
    let _undo = graph.apply(&change, delta);

    assert_eq!(graph.values()[3], 2);

    graph.restore_from(&saved);

    assert_eq!(graph.values(), [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]);
}

/// The shipped proposals only name existing variables, and swaps name two different ones.
#[test]
fn proposals_stay_in_range() {
    let (mut offsets, mut entries) = ([0; 11], [0; 30]);
    let incidence =
        Incidence::build(&PETERSEN, PETERSEN_NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [0_u8; PETERSEN_NODES];
    let graph = FactorGraph::new(&mut colors, &PETERSEN, incidence).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    let palette = [4_u8, 5, 6];
    let mut assign = AssignFrom::new(&palette).unwrap();

    for _ in 0..2_000 {
        let Change::Assign { variable, value } = assign.propose(&graph, &mut rng) else {
            panic!("AssignFrom proposes assignments only");
        };
        let Change::Swap { first, second } = SwapTwo.propose(&graph, &mut rng) else {
            panic!("SwapTwo proposes swaps only");
        };

        assert!(variable < PETERSEN_NODES && palette.contains(&value));
        assert!(first < PETERSEN_NODES && second < PETERSEN_NODES && first != second);
    }
}

/// On a single variable the swap proposal degrades to the no-op swap, which costs nothing.
#[test]
fn swap_on_one_variable_is_a_noop() {
    let edges: [Edge; 0] = [];
    let mut offsets = [0; 2];
    let incidence = Incidence::build(&edges, 1, &mut offsets, &mut []).unwrap();
    let mut colors = [7_u8];
    let mut graph = FactorGraph::new(&mut colors, &edges, incidence).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);

    let change = SwapTwo.propose(&graph, &mut rng);
    let evaluation = graph.evaluate(&change);
    let _undo = graph.apply(&change, evaluation.delta);

    assert_eq!(
        change,
        Change::Swap {
            first: 0,
            second: 0
        }
    );
    assert_eq!((evaluation.delta, evaluation.work_units), (0, 0));
    assert_eq!(graph.values(), [7]);
}
