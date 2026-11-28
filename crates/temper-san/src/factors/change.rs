//! The moves of a factor graph.

/// A local change to the variables of a [`FactorGraph`](crate::factors::FactorGraph).
///
/// These two cover most discrete problems: `Assign` for labelings such as colorings, spin
/// systems and assignments of tasks to machines, `Swap` for permutations such as orderings
/// and layouts, where the multiset of values must be preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Change<V> {
    /// Sets one variable to a new value.
    Assign {
        /// Index of the variable to set.
        variable: usize,
        /// The value it gets.
        value: V,
    },
    /// Exchanges the values of two variables. Swapping a variable with itself is a valid
    /// no-op.
    Swap {
        /// Index of one variable.
        first: usize,
        /// Index of the other variable.
        second: usize,
    },
}

impl<V> Change<V> {
    /// Returns the variables this change touches: one for `Assign`, two for `Swap`.
    ///
    /// A swap of a variable with itself reports that variable once.
    #[must_use]
    pub const fn touched(&self) -> (usize, Option<usize>) {
        match *self {
            Self::Assign { variable, .. } => (variable, None),
            Self::Swap { first, second } if first == second => (first, None),
            Self::Swap { first, second } => (first, Some(second)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Change;

    /// The touched variables are reported without duplicates.
    #[test]
    fn touched_variables_are_distinct() {
        let assign = Change::Assign {
            variable: 4,
            value: 'x',
        };
        let swap: Change<char> = Change::Swap {
            first: 2,
            second: 7,
        };
        let noop: Change<char> = Change::Swap {
            first: 3,
            second: 3,
        };

        assert_eq!(assign.touched(), (4, None));
        assert_eq!(swap.touched(), (2, Some(7)));
        assert_eq!(noop.touched(), (3, None));
    }
}
