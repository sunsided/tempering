//! Property tests: the delta derived from the graph is the true energy difference.

use proptest::collection::vec;
use proptest::prelude::{Strategy, any, prop_assert, prop_assert_eq, prop_oneof, proptest};
use temper_san::ReversibleProblem;
use temper_san::contract::delta_residual;
use temper_san::factors::{Change, Factor, FactorGraph, Incidence};

use crate::terms::Term;

/// A random graph in owned storage, from which a [`FactorGraph`] can be borrowed.
#[derive(Debug, Clone)]
struct Parts {
    /// The variable values; one to nine of them.
    values: Vec<i32>,
    /// Random factors whose scopes name existing variables, possibly repeatedly.
    terms: Vec<Term>,
    /// Buffer for the offsets of the incidence index.
    offsets: Vec<u32>,
    /// Buffer for the entries of the incidence index.
    entries: Vec<u32>,
}

impl Parts {
    /// Creates the parts from values and raw factor descriptions.
    ///
    /// Each description is a kind and three variable indices, which are reduced to the
    /// number of variables.
    fn new(values: Vec<i32>, raw: &[(u8, [usize; 3])]) -> Self {
        let count = values.len();
        let terms: Vec<Term> = raw
            .iter()
            .map(|&(kind, [a, b, c])| match kind % 3 {
                0 => Term::Differ([a % count, b % count]),
                1 => Term::Product([a % count, b % count]),
                _ => Term::Spread([a % count, b % count, c % count]),
            })
            .collect();

        Self {
            offsets: vec![0; count + 1],
            entries: vec![0; terms.len() * 3],
            values,
            terms,
        }
    }

    /// Borrows the parts as a graph.
    fn graph(&mut self) -> FactorGraph<'_, i32, Term> {
        let incidence = Incidence::build(
            &self.terms,
            self.values.len(),
            &mut self.offsets,
            &mut self.entries,
        )
        .expect("the buffers were sized for these factors");

        FactorGraph::new(&mut self.values, &self.terms, incidence)
            .expect("the index was built for these parts")
    }

    /// Reduces the variable indices of a raw change to the number of variables.
    fn fit(&self, change: Change<i32>) -> Change<i32> {
        let count = self.values.len();

        match change {
            Change::Assign { variable, value } => Change::Assign {
                variable: variable % count,
                value,
            },
            Change::Swap { first, second } => Change::Swap {
                first: first % count,
                second: second % count,
            },
        }
    }
}

/// Generates random graphs with up to nine variables and up to twelve factors.
fn parts() -> impl Strategy<Value = Parts> {
    let values = vec(-9_i32..=9, 1..10);
    let raw = vec((any::<u8>(), any::<[usize; 3]>()), 0..12);

    (values, raw).prop_map(|(values, raw)| Parts::new(values, &raw))
}

/// Generates changes with arbitrary variable indices, to be fitted to a graph.
fn changes() -> impl Strategy<Value = Change<i32>> {
    prop_oneof![
        (any::<usize>(), -9_i32..=9)
            .prop_map(|(variable, value)| Change::Assign { variable, value }),
        (any::<usize>(), any::<usize>()).prop_map(|(first, second)| Change::Swap { first, second }),
    ]
}

/// Counts the factors that mention at least one of the variables a change touches.
fn factors_touching(terms: &[Term], change: &Change<i32>) -> u64 {
    let (first, second) = change.touched();
    let touched = |term: &&Term| {
        term.scope()
            .iter()
            .any(|&variable| variable == first || Some(variable) == second)
    };

    terms.iter().filter(touched).count() as u64
}

proptest! {
    /// The evaluated delta equals the difference of two full evaluations, exactly, and the
    /// undo token restores the values.
    #[test]
    fn delta_equals_full_energy_difference(mut parts in parts(), raw in changes()) {
        let change = parts.fit(raw);
        let original = parts.values.clone();
        let mut graph = parts.graph();

        prop_assert_eq!(delta_residual(&mut graph, &change), 0);
        prop_assert_eq!(graph.values(), &original[..]);
    }

    /// Evaluation visits exactly the factors that mention a changed variable, each once.
    #[test]
    fn work_is_the_number_of_affected_factors(mut parts in parts(), raw in changes()) {
        let change = parts.fit(raw);
        let expected = factors_touching(&parts.terms, &change);

        prop_assert_eq!(parts.graph().evaluate(&change).work_units, expected);
    }

    /// Undo tokens consumed in reverse order unwind a whole sequence of changes, and the
    /// deltas along the way add up to the total energy change.
    #[test]
    fn sequences_add_up_and_unwind(mut parts in parts(), raw in vec(changes(), 0..24)) {
        let changes: Vec<_> = raw.into_iter().map(|change| parts.fit(change)).collect();
        let original = parts.values.clone();
        let mut graph = parts.graph();
        let start = graph.energy();
        let mut total = 0_i64;
        let mut undos = Vec::with_capacity(changes.len());

        for change in &changes {
            let delta = graph.evaluate(change).delta;

            total += delta;
            undos.push(graph.apply(change, delta));
        }

        prop_assert_eq!(graph.energy() - start, total);

        while let Some(undo) = undos.pop() {
            graph.undo(undo);
        }

        prop_assert_eq!(graph.values(), &original[..]);
    }

    /// Evaluating a change does not touch the variables.
    #[test]
    fn evaluation_is_pure(mut parts in parts(), raw in changes()) {
        let change = parts.fit(raw);
        let original = parts.values.clone();
        let graph = parts.graph();
        let _evaluation = graph.evaluate(&change);

        prop_assert!(graph.values() == &original[..]);
    }
}
