//! Exactly-one groups: what the group moves of the proposal work on.

use alloc::vec::Vec;

/// Sets of variables of which exactly one is meant to be set.
///
/// A constraint "exactly one of these variables" is encoded in a QUBO as a penalty. A
/// sampler that flips one bit at a time has to break the constraint to get from one valid
/// choice to another, and pays the penalty on the way. Tell the samplers where those
/// groups are, and [`Moves`](crate::qubo::Moves) also proposes moves that stay inside the
/// constraint:
///
/// - **Reassign**: in one group, clear the set variable and set another one.
/// - **Exchange** (if switched on): two groups trade the positions of their set variables.
///   This is for groups that compete for the same choices, such as the tasks of an
///   assignment problem in which every agent takes one task. Position `k` of every group
///   must then stand for the same choice. Only groups of the same size are exchanged.
///
/// The groups are a hint about the model, not a constraint of their own: the energy still
/// comes from the model alone, and single-bit flips stay part of the proposal.
///
/// # Examples
///
/// ```
/// use temper_san::qubo::Groups;
///
/// // Three tasks with four agents each, variable `task · 4 + agent`.
/// let grid = Groups::grid(3, 4);
/// assert_eq!((grid.len(), grid.exchanges()), (3, true));
/// assert_eq!(grid.group(1), [4, 5, 6, 7]);
///
/// // The same, built group by group, without exchanges.
/// let mut groups = Groups::new();
/// for task in 0..3 {
///     groups.push(&[task * 4, task * 4 + 1, task * 4 + 2, task * 4 + 3]);
/// }
/// assert_eq!(groups.with_exchange(true), grid);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Groups {
    /// Group `g` is `members[starts[g]..starts[g + 1]]`. One entry per group, plus one.
    starts: Vec<usize>,
    /// The variables of each group, groups in the order they were added.
    members: Vec<usize>,
    /// Whether two groups may trade the positions of their set variables.
    exchange: bool,
}

impl Default for Groups {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Groups {
    fn clone(&self) -> Self {
        Self {
            starts: self.starts.clone(),
            members: self.members.clone(),
            exchange: self.exchange,
        }
    }

    /// Copies `source` into the buffers of `self`, which allocates nothing if they are
    /// large enough.
    fn clone_from(&mut self, source: &Self) {
        self.starts.clone_from(&source.starts);
        self.members.clone_from(&source.members);
        self.exchange = source.exchange;
    }
}

impl Groups {
    /// Creates an empty set of groups, without exchanges.
    #[must_use]
    pub fn new() -> Self {
        Self {
            starts: Vec::from([0]),
            members: Vec::new(),
            exchange: false,
        }
    }

    /// Creates `rows` groups of `columns` variables each, with exchanges: group `r` holds
    /// the variables `r · columns` to `r · columns + columns - 1`.
    ///
    /// This is the layout of an assignment encoding whose first variables are
    /// `task · agents + agent`.
    #[must_use]
    pub fn grid(rows: usize, columns: usize) -> Self {
        let mut groups = Self::new().with_exchange(true);

        if columns > 0 {
            for row in 0..rows {
                groups.members.extend(row * columns..(row + 1) * columns);
                groups.starts.push(groups.members.len());
            }
        }

        groups
    }

    /// Adds a group of `variables`. An empty group is ignored.
    pub fn push(&mut self, variables: &[usize]) {
        if !variables.is_empty() {
            self.members.extend_from_slice(variables);
            self.starts.push(self.members.len());
        }
    }

    /// Removes all groups and keeps the buffers. The exchange switch stays as it is.
    pub fn clear(&mut self) {
        self.starts.truncate(1);
        self.members.clear();
    }

    /// Switches the exchange move between two groups on or off.
    ///
    /// Switch it on only if position `k` of every group stands for the same choice.
    #[must_use]
    pub const fn with_exchange(mut self, exchange: bool) -> Self {
        self.exchange = exchange;
        self
    }

    /// Returns `true` if two groups may trade the positions of their set variables.
    #[must_use]
    pub const fn exchanges(&self) -> bool {
        self.exchange
    }

    /// Returns the number of groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// Returns `true` if there are no groups.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the variables of group `group`, in the order they were added.
    ///
    /// # Panics
    ///
    /// Panics if `group` is not below [`len`](Self::len).
    #[must_use]
    pub fn group(&self, group: usize) -> &[usize] {
        &self.members[self.starts[group]..self.starts[group + 1]]
    }

    /// Returns the first variable of any group that is not below `variables`.
    pub(crate) fn first_outside(&self, variables: usize) -> Option<usize> {
        self.members
            .iter()
            .copied()
            .find(|&variable| variable >= variables)
    }
}

#[cfg(test)]
mod tests {
    use super::Groups;

    /// Groups keep their members in order; empty groups are dropped.
    #[test]
    fn groups_keep_their_members() {
        let mut groups = Groups::new();
        assert!(groups.is_empty());

        groups.push(&[4, 2]);
        groups.push(&[]);
        groups.push(&[7, 8, 9]);

        assert_eq!(groups.len(), 2);
        assert_eq!(groups.group(0), [4, 2]);
        assert_eq!(groups.group(1), [7, 8, 9]);
        assert_eq!(groups.first_outside(10), None);
        assert_eq!(groups.first_outside(8), Some(8));

        groups.clear();
        assert_eq!(groups, Groups::default());
    }

    /// A grid has one group per row, and none if the rows are empty.
    #[test]
    fn a_grid_has_one_group_per_row() {
        let grid = Groups::grid(2, 3);

        assert_eq!(grid.group(0), [0, 1, 2]);
        assert_eq!(grid.group(1), [3, 4, 5]);
        assert!(grid.exchanges());
        assert!(Groups::grid(4, 0).is_empty());
    }

    /// `clone_from` copies everything.
    #[test]
    fn clone_from_copies_groups_and_switch() {
        let mut target = Groups::grid(5, 5);
        let mut source = Groups::new();
        source.push(&[1, 2]);

        target.clone_from(&source);

        assert_eq!(target, source);
        assert_eq!(target.clone(), source);
    }
}
