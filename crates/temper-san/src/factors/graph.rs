//! Variables, factors and their incidence as one annealing problem.

use crate::{Energy, Error, Evaluation, ReversibleProblem, Snapshot};

use crate::factors::{Change, Factor, Incidence, View};

mod affected;

use affected::Affected;

/// A sum of local [`Factor`]s over shared variables, ready to be annealed.
///
/// The graph borrows everything: the variable values (mutably, they are the state), the
/// factors and the [`Incidence`] index built for them. It implements
/// [`ReversibleProblem`] with [`Change`] as its move, and [`Snapshot`] with a slice of
/// values as its storage.
///
/// # Cost of the operations
///
/// - [`evaluate`](ReversibleProblem::evaluate) evaluates each factor that mentions a
///   changed variable twice, once before and once after the change, and nothing else. A
///   factor that mentions both variables of a swap is visited once. The number of factors
///   visited is reported as [`Evaluation::work_units`].
/// - [`energy`](ReversibleProblem::energy) evaluates every factor. The annealer calls it at
///   start and on a resync only.
/// - `apply` and `undo` write one or two variables. The graph keeps no caches, so there is
///   nothing that could drift.
///
/// # Panics
///
/// Evaluating or applying a [`Change`] that names a variable beyond the last one panics.
/// [`AssignFrom`](crate::factors::AssignFrom) and [`SwapTwo`](crate::factors::SwapTwo) never produce one.
#[derive(Debug)]
pub struct FactorGraph<'a, V, F> {
    /// The current value of every variable. Never empty.
    values: &'a mut [V],
    /// The terms of the energy.
    factors: &'a [F],
    /// For each variable, the factors that mention it. Covers exactly `values`.
    incidence: Incidence<'a>,
}

impl<'a, V: Copy, F: Factor<V>> FactorGraph<'a, V, F> {
    /// Creates a graph from its parts.
    ///
    /// `incidence` must have been built from the same `factors`, for as many variables as
    /// `values` has.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `values` is empty, if `incidence` covers a
    /// different number of variables, or if it refers to a factor that `factors` does not
    /// contain.
    pub fn new(
        values: &'a mut [V],
        factors: &'a [F],
        incidence: Incidence<'a>,
    ) -> Result<Self, Error> {
        let consistent = !values.is_empty()
            && incidence.variables() == values.len()
            && incidence.fits(factors.len());

        if !consistent {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            values,
            factors,
            incidence,
        })
    }

    /// Returns the current value of every variable.
    #[must_use]
    pub fn values(&self) -> &[V] {
        self.values
    }

    /// Returns the factors of the graph.
    #[must_use]
    pub const fn factors(&self) -> &'a [F] {
        self.factors
    }

    /// Returns the index from variables to factors.
    #[must_use]
    pub const fn incidence(&self) -> Incidence<'a> {
        self.incidence
    }

    /// Returns the energy of the factors for which `selected` returns `true`.
    ///
    /// Useful for reports: the cost of one kind of constraint, or of the factors around one
    /// variable. Evaluates every selected factor.
    pub fn energy_where(&self, mut selected: impl FnMut(&F) -> bool) -> F::Energy {
        let view = View::of(self.values);

        self.factors
            .iter()
            .filter(|&factor| selected(factor))
            .fold(F::Energy::ZERO, |total, factor| {
                total.add_delta(factor.energy(&view))
            })
    }

    /// Returns the factors that `change` affects, each one once.
    fn affected(&self, change: &Change<V>) -> Affected<'a> {
        let (first, second) = change.touched();
        let others = second.map_or(&[][..], |variable| self.incidence.factors_of(variable));

        Affected::new(self.incidence.factors_of(first), others)
    }
}

impl<V: Copy, F: Factor<V>> ReversibleProblem for FactorGraph<'_, V, F> {
    type Move = Change<V>;
    type Undo = Change<V>;
    type Energy = F::Energy;

    fn energy(&self) -> F::Energy {
        self.energy_where(|_| true)
    }

    fn evaluate(&self, change: &Change<V>) -> Evaluation<F::Energy> {
        let before = View::of(self.values);
        let after = View::after(self.values, *change);
        let mut delta = F::Energy::ZERO;
        let mut visited = 0_u64;

        for index in self.affected(change) {
            let factor = &self.factors[index as usize];

            delta = delta.add_delta(factor.energy(&after) - factor.energy(&before));
            visited += 1;
        }

        Evaluation::with_work(delta, visited)
    }

    fn apply(&mut self, change: &Change<V>, _delta: F::Energy) -> Change<V> {
        match *change {
            Change::Assign { variable, value } => Change::Assign {
                variable,
                value: core::mem::replace(&mut self.values[variable], value),
            },
            Change::Swap { first, second } => {
                self.values.swap(first, second);

                *change
            }
        }
    }

    fn undo(&mut self, undo: Change<V>) {
        let _redo = self.apply(&undo, F::Energy::ZERO);
    }
}

impl<V: Copy, F> Snapshot for FactorGraph<'_, V, F> {
    type Snapshot = [V];

    /// Copies the variable values into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not have one element per variable.
    fn snapshot_into(&self, out: &mut [V]) {
        out.copy_from_slice(self.values);
    }

    /// Replaces the variable values with those in `snapshot`.
    ///
    /// # Panics
    ///
    /// Panics if `snapshot` does not have one element per variable.
    fn restore_from(&mut self, snapshot: &[V]) {
        self.values.copy_from_slice(snapshot);
    }
}
