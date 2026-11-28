//! QUBO terms on a `temper_san::factors` graph: the same energy, the same ground state.

use planning_qubo::Qubo;
use temper_san::contract::delta_residual;
use temper_san::factors::{FactorGraph, Incidence};
use temper_san::qubo::Flips;
use temper_san::qubo::factors::{Term, incidence_entries, terms};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Budget, FixedGeometric, Proposal, ReversibleProblem, Symmetric};

use crate::support::{assignment_model, chain_model, ground_energy};

/// The index buffers of a factor graph over the terms of a QUBO.
struct Buffers {
    /// The terms of the QUBO.
    terms: Vec<Term<i64>>,
    /// One offset per variable, plus one.
    offsets: Vec<u32>,
    /// One entry per variable of each term.
    entries: Vec<u32>,
    /// The value of each variable.
    values: Vec<bool>,
}

impl Buffers {
    /// Sizes the buffers for `qubo`, with every variable cleared.
    fn of(qubo: &Qubo<i64>) -> Self {
        let terms = terms(qubo);
        let entries = vec![0; incidence_entries(&terms)];

        Self {
            terms,
            offsets: vec![0; qubo.num_variables() + 1],
            entries,
            values: vec![false; qubo.num_variables()],
        }
    }

    /// Builds the factor graph over the buffers.
    fn graph(&mut self) -> FactorGraph<'_, bool, Term<i64>> {
        let incidence = Incidence::build(
            &self.terms,
            self.values.len(),
            &mut self.offsets,
            &mut self.entries,
        )
        .expect("the buffers fit");

        FactorGraph::new(&mut self.values, &self.terms, incidence).expect("consistent parts")
    }
}

/// The graph energy is the QUBO energy for every assignment, and flips predict it.
#[test]
fn the_graph_energy_is_the_qubo_energy() {
    let qubo = chain_model(2);
    let mut buffers = Buffers::of(&qubo);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(6);
    let mut flips = Flips::uniform();
    let mut graph = buffers.graph();

    for _ in 0..200 {
        let change = flips.propose(&graph, &mut rng);
        assert_eq!(delta_residual(&mut graph, &change), 0);

        let delta = graph.evaluate(&change).delta;
        let _undo = graph.apply(&change, delta);

        assert_eq!(graph.energy(), qubo.energy(graph.values()));
    }
}

/// Annealing the factor graph reaches the ground state of the QUBO.
#[test]
fn annealing_the_graph_finds_the_ground_state() -> Result<(), temper_san::Error> {
    let qubo = assignment_model();
    let mut buffers = Buffers::of(&qubo);
    let mut graph = buffers.graph();

    let mut flips = Symmetric(Flips::in_order());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    let cooling = FixedGeometric::from_f64(120.0, 0.999)?;
    let mut annealer = Annealer::new(cooling, &graph)?;

    annealer.advance(&mut graph, &mut flips, &mut rng, &mut Budget::Steps(8_000))?;

    assert_eq!(annealer.state().best_energy, ground_energy(&qubo));

    Ok(())
}
