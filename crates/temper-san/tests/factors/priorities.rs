//! Lexicographic factor energies and weighted factors.

use temper_san::factors::{AssignFrom, Factor, FactorGraph, Incidence, View, Weighted};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, Budget, FixedGeometric, Lexicographic, ReversibleProblem, Snapshot, Symmetric,
};

/// An energy with conflicts on the first level and the cost of the colors on the second.
type Score = Lexicographic<i32, 2>;

/// The terms of a coloring in which conflicts are forbidden and high colors merely cost.
#[derive(Debug, Clone, Copy)]
enum Rule {
    /// Hard: both nodes must have different colors.
    Conflict([usize; 2]),
    /// Soft: a node costs the number of its color.
    Price(usize),
}

impl Factor<u8> for Rule {
    type Energy = Score;

    fn scope(&self) -> &[usize] {
        match self {
            Self::Conflict(nodes) => nodes,
            Self::Price(node) => core::slice::from_ref(node),
        }
    }

    fn energy(&self, colors: &View<'_, u8>) -> Score {
        match *self {
            Self::Conflict([a, b]) => [i32::from(colors.get(a) == colors.get(b)), 0].into(),
            Self::Price(node) => [0, i32::from(colors.get(node))].into(),
        }
    }
}

/// A triangle of nodes 0, 1 and 2 with a tail 2 - 3 - 4, and a price on every node.
const RULES: [Rule; 10] = [
    Rule::Conflict([0, 1]),
    Rule::Conflict([1, 2]),
    Rule::Conflict([2, 0]),
    Rule::Conflict([2, 3]),
    Rule::Conflict([3, 4]),
    Rule::Price(0),
    Rule::Price(1),
    Rule::Price(2),
    Rule::Price(3),
    Rule::Price(4),
];

/// Number of nodes the rules are about.
const NODES: usize = 5;

/// Returns the coloring with the given number: its base-3 digits are the colors.
fn coloring(code: usize) -> [u8; NODES] {
    let mut rest = code;

    core::array::from_fn(|_| {
        let color = u8::try_from(rest % 3).expect("a remainder below three");
        rest /= 3;

        color
    })
}

/// Returns the lexicographically lowest score over all `3^5` colorings.
fn optimum(graph: &mut FactorGraph<'_, u8, Rule>) -> Score {
    let mut best = graph.energy();

    for code in 0..3_usize.pow(5) {
        graph.restore_from(&coloring(code));

        if graph.energy() < best {
            best = graph.energy();
        }
    }

    best
}

/// With per-level temperatures the annealer finds the lexicographic optimum: no conflict,
/// and among the conflict-free colorings the cheapest one.
#[test]
fn hard_level_dominates_the_soft_level() {
    let (mut offsets, mut entries) = ([0; NODES + 1], [0; 15]);
    let incidence = Incidence::build(&RULES, NODES, &mut offsets, &mut entries).unwrap();
    let mut colors = [2_u8; NODES];
    let mut graph = FactorGraph::new(&mut colors, &RULES, incidence).unwrap();
    let target = optimum(&mut graph);

    // The triangle needs the colors 0, 1 and 2; the tail can reuse the two cheapest.
    assert_eq!(target, Score::from([0, 4]));

    graph.restore_from(&[2; NODES]);
    let palette = [0_u8, 1, 2];
    let mut proposal = Symmetric(AssignFrom::new(&palette).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
    let hard = FixedGeometric::from_f64(1.0, 0.99).unwrap();
    let soft = FixedGeometric::from_f64(2.0, 0.995).unwrap();
    let mut annealer = Annealer::new([hard, soft], &graph).unwrap();

    annealer
        .advance(
            &mut graph,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(3_000),
        )
        .unwrap();

    assert_eq!(annealer.state().best_energy, target);
}

/// A weight scales the energy of a factor, and with it the delta of a move.
#[test]
fn weights_scale_factor_energies() {
    /// Costs one unit if both nodes have the same color.
    #[derive(Debug, Clone, Copy)]
    struct Same([usize; 2]);

    impl Factor<u8> for Same {
        type Energy = i32;

        fn scope(&self) -> &[usize] {
            &self.0
        }

        fn energy(&self, colors: &View<'_, u8>) -> i32 {
            i32::from(colors.get(self.0[0]) == colors.get(self.0[1]))
        }
    }

    let factors = [
        Weighted::new(7, Same([0, 1])),
        Weighted::new(2, Same([1, 2])),
    ];
    let (mut offsets, mut entries) = ([0; 4], [0; 4]);
    let incidence = Incidence::build(&factors, 3, &mut offsets, &mut entries).unwrap();
    let mut colors = [1_u8; 3];
    let graph = FactorGraph::new(&mut colors, &factors, incidence).unwrap();
    let change = temper_san::factors::Change::Assign {
        variable: 0,
        value: 0,
    };

    assert_eq!(graph.energy(), 9);
    assert_eq!(graph.evaluate(&change).delta, -7);
}
