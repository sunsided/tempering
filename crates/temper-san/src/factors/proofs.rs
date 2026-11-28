//! Kani proof harnesses for the incremental energy of a factor graph.
//!
//! Compiled only by `cargo kani`, which sets `cfg(kani)`. The graph evaluates a move by
//! visiting the factors that touch the changed variables, once each. That bookkeeping is
//! where a delta goes wrong without any test noticing, so it is proven here for *every*
//! assignment, every weight and every move of a small graph, including the cases that are
//! easy to get wrong: a factor that holds both swapped variables, a factor that names a
//! variable twice, and a variable no factor mentions. Run with `task verify:kani`.

use crate::{ReversibleProblem, contract};

use crate::factors::{Change, Factor, FactorGraph, Incidence, View};

/// Number of variables of the proven graph.
const VARIABLES: usize = 4;

/// Number of values a variable can take; two already make every factor clash or not.
const COLORS: u8 = 2;

/// Scopes of the factors: a pair, a scope that repeats a variable and shares one with the
/// pair, and a single variable. Variable 3 is in no scope.
const SCOPES: [&[usize]; 3] = [&[0, 1], &[1, 2, 1], &[2]];

/// A factor that charges its weight for every scope position whose value equals that of the
/// next position, and for a first value of zero.
#[derive(Debug, Clone, Copy)]
struct Clash {
    /// The variables the factor reads; may repeat a variable.
    scope: &'static [usize],
    /// The price of one clash; any sign, and small enough that no energy can overflow.
    weight: i32,
}

impl Factor<u8> for Clash {
    type Energy = i32;

    fn scope(&self) -> &[usize] {
        self.scope
    }

    fn energy(&self, values: &View<'_, u8>) -> i32 {
        // Adding the weight per clash instead of multiplying keeps the formula linear, which
        // the solver handles in seconds; a symbolic product takes it hours.
        let mut energy = if values.get(self.scope[0]) == 0 {
            self.weight
        } else {
            0
        };

        for pair in self.scope.windows(2) {
            if values.get(pair[0]) == values.get(pair[1]) {
                energy += self.weight;
            }
        }

        energy
    }
}

/// Returns the factors over [`SCOPES`], each with any weight.
fn any_factors() -> [Clash; SCOPES.len()] {
    SCOPES.map(|scope| Clash {
        scope,
        weight: i32::from(kani::any::<i8>()),
    })
}

/// Returns any assignment of colors to the variables.
fn any_values() -> [u8; VARIABLES] {
    let values: [u8; VARIABLES] = kani::any();
    kani::assume(values.iter().all(|&value| value < COLORS));

    values
}

/// Returns any variable of the graph.
fn any_variable() -> usize {
    let variable: usize = kani::any();
    kani::assume(variable < VARIABLES);

    variable
}

/// Returns any move: an assignment of any color, or a swap of any two variables, which may
/// be the same one.
fn any_change() -> Change<u8> {
    if kani::any() {
        let value: u8 = kani::any();
        kani::assume(value < COLORS);

        Change::Assign {
            variable: any_variable(),
            value,
        }
    } else {
        Change::Swap {
            first: any_variable(),
            second: any_variable(),
        }
    }
}

/// The evaluated delta of every move equals the difference of the full energies.
#[kani::proof]
#[kani::unwind(8)]
fn delta_equals_the_full_energy_difference() {
    let factors = any_factors();
    let mut values = any_values();
    let (mut offsets, mut entries) = ([0_u32; VARIABLES + 1], [0_u32; 8]);
    let incidence = Incidence::build(&factors, VARIABLES, &mut offsets, &mut entries).unwrap();
    let mut graph = FactorGraph::new(&mut values, &factors, incidence).unwrap();

    assert!(contract::delta_residual(&mut graph, &any_change()) == 0);
}

/// Applying and undoing any move restores the assignment.
#[kani::proof]
#[kani::unwind(8)]
fn apply_then_undo_restores_the_values() {
    let factors = any_factors();
    let mut values = any_values();
    let original = values;
    let (mut offsets, mut entries) = ([0_u32; VARIABLES + 1], [0_u32; 8]);
    let incidence = Incidence::build(&factors, VARIABLES, &mut offsets, &mut entries).unwrap();
    let mut graph = FactorGraph::new(&mut values, &factors, incidence).unwrap();
    let change = any_change();

    let delta = graph.evaluate(&change).delta;
    let undo = graph.apply(&change, delta);
    graph.undo(undo);

    assert!(graph.values() == original);
}

/// A move is charged one work unit per affected factor, and each affected factor once.
#[kani::proof]
#[kani::unwind(8)]
fn work_counts_each_affected_factor_once() {
    let factors = any_factors();
    let mut values = any_values();
    let (mut offsets, mut entries) = ([0_u32; VARIABLES + 1], [0_u32; 8]);
    let incidence = Incidence::build(&factors, VARIABLES, &mut offsets, &mut entries).unwrap();
    let graph = FactorGraph::new(&mut values, &factors, incidence).unwrap();
    let change = any_change();
    let (first, second) = change.touched();

    let affected = SCOPES
        .iter()
        .filter(|scope| scope.contains(&first) || second.is_some_and(|v| scope.contains(&v)))
        .count();

    assert!(graph.evaluate(&change).work_units == affected as u64);
}
