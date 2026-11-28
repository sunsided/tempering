//! QUBO terms as factors of a `temper_san::factors` graph.
//!
//! [`QuboState`](crate::qubo::QuboState) is the fast way to anneal a pure QUBO. This module is
//! for the case where the QUBO is only *part* of the energy: its terms become [`Factor`]s,
//! so a [`FactorGraph`] can hold them next to factors that are not quadratic, such as a
//! capacity constraint written directly instead of with slack bits. A factor type for
//! such a graph is an `enum` over [`Term`] and the other kinds.

use alloc::vec::Vec;

use crate::factors::{Change, Factor, FactorGraph, View};
use crate::{Energy, Proposal};
use planning_qubo::{Coefficient, Qubo};
use rand_core::Rng;

use crate::qubo::Flips;

/// One term of a QUBO energy, as a factor over boolean variables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Term<T> {
    /// The constant energy term. Reads no variable.
    Offset(T),
    /// `weight · x` for one variable.
    Linear {
        /// The variable `x`.
        variable: [usize; 1],
        /// The coefficient `aᵢ`.
        weight: T,
    },
    /// `weight · x · y` for two different variables.
    Pair {
        /// The variables `x` and `y`.
        variables: [usize; 2],
        /// The coefficient `bᵢⱼ`.
        weight: T,
    },
}

impl<T: Coefficient + Energy> Factor<bool> for Term<T> {
    type Energy = T;

    fn scope(&self) -> &[usize] {
        match self {
            Self::Offset(_) => &[],
            Self::Linear { variable, .. } => variable,
            Self::Pair { variables, .. } => variables,
        }
    }

    fn energy(&self, values: &View<'_, bool>) -> T {
        let (active, weight) = match *self {
            Self::Offset(offset) => (true, offset),
            Self::Linear { variable, weight } => (values.get(variable[0]), weight),
            Self::Pair { variables, weight } => {
                (values.get(variables[0]) && values.get(variables[1]), weight)
            }
        };

        if active { weight } else { <T as Energy>::ZERO }
    }
}

/// Returns the terms of `qubo`: the offset, then the linear terms, then the pairs.
///
/// Terms with a zero coefficient are left out, except for the offset, which is always the
/// first term. The sum of the terms is [`Qubo::energy`].
///
/// # Examples
///
/// ```
/// use planning_qubo::Qubo;
/// use temper_san::factors::{FactorGraph, Incidence};
/// use temper_san::qubo::factors::terms;
/// use temper_san::ReversibleProblem;
///
/// let mut qubo = Qubo::<i64>::new(2);
/// qubo.add_offset(1);
/// qubo.add_linear(1, -3);
/// qubo.add_quadratic(0, 1, 10);
///
/// let terms = terms(&qubo);
/// let mut values = [true, true];
/// let mut offsets = [0_u32; 3];
/// let mut entries = [0_u32; 3];
/// let incidence = Incidence::build(&terms, values.len(), &mut offsets, &mut entries)?;
/// let graph = FactorGraph::new(&mut values, &terms, incidence)?;
///
/// assert_eq!(graph.energy(), qubo.energy(&[true, true]));
/// # Ok::<(), temper_san::Error>(())
/// ```
#[must_use]
pub fn terms<T: Coefficient + Energy>(qubo: &Qubo<T>) -> Vec<Term<T>> {
    let linear = (0..qubo.num_variables())
        .map(|variable| (variable, qubo.linear(variable)))
        .filter(|&(_, weight)| is_nonzero(weight))
        .map(|(variable, weight)| Term::Linear {
            variable: [variable],
            weight,
        });
    let pairs = qubo
        .quadratic_terms()
        .filter(|&(_, _, weight)| is_nonzero(weight))
        .map(|(i, j, weight)| Term::Pair {
            variables: [i, j],
            weight,
        });

    core::iter::once(Term::Offset(qubo.offset()))
        .chain(linear)
        .chain(pairs)
        .collect()
}

/// Returns `true` unless `weight` is zero.
fn is_nonzero<T: Coefficient>(weight: T) -> bool {
    weight != T::ZERO
}

/// Returns the number of incidence entries that `terms` need: the sum of their scopes.
///
/// This is the length of the `entries` buffer of
/// [`Incidence::build`](crate::factors::Incidence::build); the `offsets` buffer needs one
/// element per variable plus one.
#[must_use]
pub fn incidence_entries<T: Coefficient + Energy>(terms: &[Term<T>]) -> usize {
    terms.iter().map(|term| term.scope().len()).sum()
}

impl<F: Factor<bool>> Proposal<FactorGraph<'_, bool, F>> for Flips {
    /// Returns the change that inverts one boolean variable of the graph.
    fn propose<R: Rng + ?Sized>(
        &mut self,
        graph: &FactorGraph<'_, bool, F>,
        rng: &mut R,
    ) -> Change<bool> {
        let values = graph.values();
        let variable = self.pick(values.len(), rng);

        Change::Assign {
            variable,
            value: !values[variable],
        }
    }
}
