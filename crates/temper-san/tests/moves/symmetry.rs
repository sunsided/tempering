//! Every generator is a symmetric kernel: each move and its inverse are drawn equally often.
//!
//! On a small state the generators are sampled many times; a move and the move that
//! undoes it must come up with counts that agree within a few standard deviations.

use std::collections::HashMap;
use std::hash::Hash;

use temper_san::moves::{
    Edge, EdgeList, EdgeSwap, EdgeSwaps, InsertRemove, Membership, Mix, Relocate, Relocations,
    Reversals, Reverse, Rewire, Rewirings, Rotate, Rotations, Selection, Sequence, SequenceMove,
    Swap, Swaps, TourMove,
};
use temper_san::rng::SplitMix64;
use temper_san::{Energy, Evaluation, Proposal, ReversibleProblem};

/// Number of proposals drawn per generator.
const DRAWS: usize = 120_000;

/// A sequence of five items, also seen as a selection with an active prefix.
#[derive(Debug, Clone)]
struct Items {
    /// The items.
    items: [u8; 5],
    /// Length of the active prefix.
    active: usize,
}

impl Sequence for Items {
    fn sequence_len(&self) -> usize {
        self.items.len()
    }
}

impl Selection for Items {
    fn sequence_len(&self) -> usize {
        self.items.len()
    }

    fn active_len(&self) -> usize {
        self.active
    }
}

/// A move on [`Items`]: a sequence move or a membership move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ItemsMove {
    /// Rearranges the items.
    Tour(TourMove),
    /// Changes the active prefix.
    Member(Membership),
}

/// Converts each sequence move into an [`ItemsMove`].
macro_rules! from_tour {
    ($($mv:ty),+) => {
        $(impl From<$mv> for ItemsMove {
            fn from(mv: $mv) -> Self {
                Self::Tour(mv.into())
            }
        })+
    };
}

from_tour!(Swap, Relocate, Reverse, Rotate);

impl From<Membership> for ItemsMove {
    fn from(mv: Membership) -> Self {
        Self::Member(mv)
    }
}

impl ReversibleProblem for Items {
    type Move = ItemsMove;
    type Undo = ItemsMove;
    type Energy = i64;

    fn energy(&self) -> i64 {
        0
    }

    fn evaluate(&self, _mv: &ItemsMove) -> Evaluation<i64> {
        0.into()
    }

    fn apply(&mut self, mv: &ItemsMove, _delta: i64) -> ItemsMove {
        match mv {
            ItemsMove::Tour(tour) => {
                tour.apply(&mut self.items);
                ItemsMove::Tour(tour.inverse())
            }
            ItemsMove::Member(member) => {
                member.apply(&mut self.items, &mut self.active);
                ItemsMove::Member(member.inverse())
            }
        }
    }

    fn undo(&mut self, undo: ItemsMove) {
        self.apply(&undo, 0);
    }
}

/// Checks that moving from `state` and back has the same probability as the reverse,
/// by sampling: for every move drawn from `state`, the resulting state is reached and
/// its own draws are counted for the move back.
fn assert_symmetric<P, Q, K>(state: &P, proposal: &mut Q, key: impl Fn(&P) -> K)
where
    P: ReversibleProblem + Clone,
    P::Move: Copy,
    Q: Proposal<P>,
    K: Eq + Hash + Clone + core::fmt::Debug,
{
    let mut rng = SplitMix64::new(99);
    let forward = transitions(state, proposal, &key, &mut rng);

    for (target, &count) in &forward {
        let Some(reached) = reach(state, proposal, &key, target, &mut rng) else {
            continue;
        };

        let backward = transitions(&reached, proposal, &key, &mut rng);
        let back = backward.get(&key(state)).copied().unwrap_or(0);
        let (count, back) = (as_real(count), as_real(back));
        let spread = 5.0 * (count + back).sqrt() + 10.0;

        assert!(
            (count - back).abs() < spread,
            "{target:?}: forward {count}, backward {back}"
        );
    }
}

/// Converts a count of draws, which stays far below 2^32, to `f64`.
fn as_real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap())
}

/// Counts how often each successor state of `state` is proposed.
fn transitions<P, Q, K>(
    state: &P,
    proposal: &mut Q,
    key: &impl Fn(&P) -> K,
    rng: &mut SplitMix64,
) -> HashMap<K, usize>
where
    P: ReversibleProblem + Clone,
    Q: Proposal<P>,
    K: Eq + Hash,
{
    let mut counts = HashMap::new();

    for _ in 0..DRAWS {
        let mut next = state.clone();
        let mv = proposal.propose(state, rng);
        next.apply(&mv, <P::Energy as Energy>::ZERO);
        *counts.entry(key(&next)).or_insert(0) += 1;
    }

    counts
}

/// Returns a state with the given key, found by proposing from `state`.
fn reach<P, Q, K>(
    state: &P,
    proposal: &mut Q,
    key: &impl Fn(&P) -> K,
    target: &K,
    rng: &mut SplitMix64,
) -> Option<P>
where
    P: ReversibleProblem + Clone,
    Q: Proposal<P>,
    K: Eq,
{
    (0..DRAWS).find_map(|_| {
        let mut next = state.clone();
        let mv = proposal.propose(state, rng);
        next.apply(&mv, <P::Energy as Energy>::ZERO);

        (key(&next) == *target).then_some(next)
    })
}

/// The starting state of the sequence tests.
fn items() -> Items {
    Items {
        items: [0, 1, 2, 3, 4],
        active: 2,
    }
}

/// The state key of a sequence: the order of all items.
fn order(items: &Items) -> ([u8; 5], usize) {
    (items.items, items.active)
}

/// Swaps, relocations, 2-opt and or-opt are each symmetric.
#[test]
fn sequence_generators_are_symmetric() {
    assert_symmetric(&items(), &mut Swaps, order);
    assert_symmetric(&items(), &mut Relocations, order);
    assert_symmetric(&items(), &mut Reversals, order);
    assert_symmetric(&items(), &mut Rotations::new(2).unwrap(), order);
}

/// A weighted mixture of symmetric generators is symmetric.
#[test]
fn mixtures_are_symmetric() {
    let mut mix = Mix::new((Reversals, Relocations, Swaps), [3, 2, 1]).unwrap();

    assert_symmetric(&items(), &mut mix, order);
}

/// Insertion and removal balance each other.
#[test]
fn membership_is_symmetric() {
    assert_symmetric(&items(), &mut InsertRemove, order);

    let empty = Items {
        active: 0,
        ..items()
    };
    assert_symmetric(&empty, &mut InsertRemove, order);
}

/// A small graph for the rewiring generators.
#[derive(Debug, Clone)]
struct Graph([Edge; 3]);

/// A move on [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphMove {
    /// One endpoint.
    Rewire(Rewire),
    /// Two edges.
    Swap(EdgeSwap),
}

impl From<Rewire> for GraphMove {
    fn from(mv: Rewire) -> Self {
        Self::Rewire(mv)
    }
}

impl From<EdgeSwap> for GraphMove {
    fn from(mv: EdgeSwap) -> Self {
        Self::Swap(mv)
    }
}

impl EdgeList for Graph {
    fn node_count(&self) -> usize {
        4
    }

    fn edges(&self) -> &[Edge] {
        &self.0
    }
}

impl ReversibleProblem for Graph {
    type Move = GraphMove;
    type Undo = GraphMove;
    type Energy = i64;

    fn energy(&self) -> i64 {
        0
    }

    fn evaluate(&self, _mv: &GraphMove) -> Evaluation<i64> {
        0.into()
    }

    fn apply(&mut self, mv: &GraphMove, _delta: i64) -> GraphMove {
        match mv {
            GraphMove::Rewire(rewire) => {
                rewire.apply(&mut self.0);
                GraphMove::Rewire(rewire.inverse())
            }
            GraphMove::Swap(swap) => {
                swap.apply(&mut self.0);
                GraphMove::Swap(swap.inverse())
            }
        }
    }

    fn undo(&mut self, undo: GraphMove) {
        self.apply(&undo, 0);
    }
}

/// Rewiring and double-edge swaps are symmetric.
#[test]
fn graph_generators_are_symmetric() {
    let graph = Graph([[0, 1], [1, 2], [2, 3]]);

    assert_symmetric(&graph, &mut Rewirings, |graph: &Graph| graph.0);
    assert_symmetric(&graph, &mut EdgeSwaps, |graph: &Graph| graph.0);
}

/// Relocating and moving back is a single relocation pair, so a relocation's inverse is
/// a relocation.
#[test]
fn relocation_inverse_is_a_relocation() {
    let mv = Relocate { from: 1, to: 3 };

    assert_eq!(mv.inverse(), Relocate { from: 3, to: 1 });
}
