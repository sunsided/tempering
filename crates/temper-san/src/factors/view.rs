//! A read-only look at the variables, optionally with a change applied on top.

use crate::factors::Change;

/// The variable values a [`Factor`](crate::factors::Factor) reads its inputs from.
///
/// A view is either the current assignment or the current assignment with one
/// [`Change`] laid over it. The second kind is how a
/// [`FactorGraph`](crate::factors::FactorGraph) asks a factor what its energy *would be* after a
/// move, without touching the variables. A factor does not need to know which kind it got.
#[derive(Debug, Clone, Copy)]
pub struct View<'a, V> {
    /// The current values of all variables.
    values: &'a [V],
    /// A change to read through, if any.
    change: Option<Change<V>>,
}

impl<'a, V: Copy> View<'a, V> {
    /// Creates a view of the values as they are.
    #[must_use]
    pub const fn of(values: &'a [V]) -> Self {
        Self {
            values,
            change: None,
        }
    }

    /// Creates a view of the values as they would be after `change`.
    #[must_use]
    pub const fn after(values: &'a [V], change: Change<V>) -> Self {
        Self {
            values,
            change: Some(change),
        }
    }

    /// Returns the value of `variable`.
    ///
    /// # Panics
    ///
    /// Panics if `variable` is not the index of a variable. A factor whose scope was
    /// accepted by [`Incidence::build`](crate::factors::Incidence::build) only names valid indices.
    #[must_use]
    pub fn get(&self, variable: usize) -> V {
        match self.change {
            Some(Change::Assign {
                variable: changed,
                value,
            }) if changed == variable => value,
            Some(Change::Swap { first, second }) if first == variable => self.values[second],
            Some(Change::Swap { first, second }) if second == variable => self.values[first],
            _ => self.values[variable],
        }
    }

    /// Returns the number of variables.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if there are no variables.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::View;
    use crate::factors::Change;

    /// A plain view reads the values; a view after a change reads through it.
    #[test]
    fn views_read_through_changes() {
        let values = [10, 20, 30];
        let plain = View::of(&values);
        let assigned = View::after(
            &values,
            Change::Assign {
                variable: 1,
                value: 99,
            },
        );
        let swapped = View::after(
            &values,
            Change::Swap {
                first: 0,
                second: 2,
            },
        );

        assert_eq!([plain.get(0), plain.get(1), plain.get(2)], [10, 20, 30]);
        assert_eq!(
            [assigned.get(0), assigned.get(1), assigned.get(2)],
            [10, 99, 30]
        );
        assert_eq!(
            [swapped.get(0), swapped.get(1), swapped.get(2)],
            [30, 20, 10]
        );
        assert_eq!(plain.len(), 3);
        assert!(!plain.is_empty());
    }
}
