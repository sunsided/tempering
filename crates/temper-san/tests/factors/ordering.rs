//! A permutation problem: laying out a chain so that linked items sit next to each other.

use temper_san::factors::{Change, Factor, FactorGraph, Incidence, SwapTwo, View};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Budget, FixedGeometric, ReversibleProblem, Symmetric};

/// Number of items, and of slots to put them in.
const ITEMS: usize = 12;

/// A link between two items; costs the distance between the slots they are in.
#[derive(Debug, Clone, Copy)]
struct Link([usize; 2]);

impl Factor<u8> for Link {
    type Energy = i32;

    fn scope(&self) -> &[usize] {
        &self.0
    }

    fn energy(&self, slots: &View<'_, u8>) -> i32 {
        i32::from(slots.get(self.0[0]).abs_diff(slots.get(self.0[1])))
    }
}

/// Returns the links of a chain: item `i` is linked to item `i + 1`.
fn chain() -> [Link; ITEMS - 1] {
    core::array::from_fn(|item| Link([item, item + 1]))
}

/// Returns a start layout that scatters the chain: item `i` in slot `5 · i mod 12`.
fn scattered() -> [u8; ITEMS] {
    core::array::from_fn(|item| u8::try_from(item * 5 % ITEMS).expect("slots fit into u8"))
}

/// Returns `true` if every slot is used exactly once.
fn is_permutation(slots: &[u8]) -> bool {
    (0..ITEMS).all(|slot| {
        slots
            .iter()
            .filter(|&&used| usize::from(used) == slot)
            .count()
            == 1
    })
}

/// A swap of two linked items visits their shared link once, so the delta stays exact.
#[test]
fn shared_factors_are_visited_once() {
    let links = chain();
    let (mut offsets, mut entries) = ([0; ITEMS + 1], [0; 2 * ITEMS]);
    let incidence = Incidence::build(&links, ITEMS, &mut offsets, &mut entries).unwrap();
    let mut slots = scattered();
    let mut graph = FactorGraph::new(&mut slots, &links, incidence).unwrap();
    let neighbors = Change::Swap {
        first: 4,
        second: 5,
    };
    let strangers = Change::Swap {
        first: 2,
        second: 9,
    };

    // Items 4 and 5 touch the links 3-4, 4-5 and 5-6; items 2 and 9 touch four links.
    assert_eq!(graph.evaluate(&neighbors).work_units, 3);
    assert_eq!(graph.evaluate(&strangers).work_units, 4);

    for change in [neighbors, strangers] {
        let before = graph.energy();
        let delta = graph.evaluate(&change).delta;
        let _undo = graph.apply(&change, delta);

        assert_eq!(graph.energy() - before, delta);
    }
}

/// Annealing with swaps straightens the chain: every link has length one, and the layout
/// is still a permutation.
#[test]
fn swaps_straighten_the_chain() {
    let links = chain();
    let (mut offsets, mut entries) = ([0; ITEMS + 1], [0; 2 * ITEMS]);
    let incidence = Incidence::build(&links, ITEMS, &mut offsets, &mut entries).unwrap();
    let mut slots = scattered();
    let mut graph = FactorGraph::new(&mut slots, &links, incidence).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
    let cooling = FixedGeometric::from_f64(4.0, 0.9995).unwrap();
    let mut annealer = Annealer::with_checkpoint(cooling, &graph, [0_u8; ITEMS]).unwrap();

    annealer
        .advance(
            &mut graph,
            &mut Symmetric(SwapTwo),
            &mut rng,
            &mut Budget::Steps(20_000),
        )
        .unwrap();
    annealer.restore_best(&mut graph);

    assert_eq!(graph.energy(), 11);
    assert!(is_permutation(graph.values()));
}
