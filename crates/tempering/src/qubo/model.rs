//! A QUBO model laid out for single-bit flips.

use alloc::vec::Vec;

use planning_qubo::{Coefficient, Qubo};

use crate::qubo::{GroupOutOfRange, Groups};

/// The natural logarithm of 2: a move accepted with probability 1/2 worsens by `T · ln 2`.
const LN_2: f64 = core::f64::consts::LN_2;

/// The natural logarithm of 100: a move accepted with probability 1/100 worsens by
/// `T · ln 100`.
const LN_100: f64 = 4.605_170_185_988_092;

/// The coefficients of a [`Qubo`] by variable, in compressed sparse rows.
///
/// The energy of an assignment `x` is `offset + Σᵢ aᵢ·xᵢ + Σ_{i<j} bᵢⱼ·xᵢ·xⱼ`. The rows hold
/// each pair twice, once per end, so that the neighbors of a variable are one contiguous
/// slice. A model is immutable while states refer to it and is shared by reference: one
/// instance serves every replica and every thread.
///
/// [`rebuild`](Self::rebuild) for a model with the same number of variables and pairs as
/// the previous one reuses all buffers and allocates nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct Model<T> {
    /// The constant energy term.
    offset: T,
    /// The linear coefficient `aᵢ` of each variable.
    linear: Vec<T>,
    /// Row `i` is `neighbors[starts[i]..starts[i + 1]]`. One entry per variable, plus one.
    starts: Vec<usize>,
    /// The pairs `(j, bᵢⱼ)` of each row, rows in variable order.
    neighbors: Vec<(usize, T)>,
    /// Scratch space of [`fill_rows`](Self::fill_rows): the next free slot of each row.
    cursor: Vec<usize>,
    /// The exactly-one groups of the variables, for the group moves of the proposal.
    groups: Groups,
}

impl<T: Coefficient> Default for Model<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Coefficient> From<&Qubo<T>> for Model<T> {
    fn from(qubo: &Qubo<T>) -> Self {
        let mut model = Self::new();
        model.rebuild(qubo);

        model
    }
}

impl<T: Coefficient> Model<T> {
    /// Creates a model without variables. Its energy is zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            offset: T::ZERO,
            linear: Vec::new(),
            starts: Vec::from([0]),
            neighbors: Vec::new(),
            cursor: Vec::new(),
            groups: Groups::new(),
        }
    }

    /// Replaces the contents with `qubo` and reuses the buffers of the previous model.
    ///
    /// The groups are removed, because they describe the previous model.
    pub fn rebuild(&mut self, qubo: &Qubo<T>) {
        let variables = qubo.num_variables();

        self.groups.clear();

        self.offset = qubo.offset();
        self.linear.clear();
        self.linear.extend((0..variables).map(|i| qubo.linear(i)));

        self.fill_row_starts(qubo);
        self.fill_rows(qubo);
    }

    /// Computes the row starts from the number of pairs of each variable.
    fn fill_row_starts(&mut self, qubo: &Qubo<T>) {
        self.starts.clear();
        self.starts.resize(qubo.num_variables() + 1, 0);

        for (i, j, _) in qubo.quadratic_terms() {
            self.starts[i + 1] += 1;
            self.starts[j + 1] += 1;
        }

        for row in 1..self.starts.len() {
            self.starts[row] += self.starts[row - 1];
        }
    }

    /// Writes each pair into the rows of both of its ends. Needs the row starts.
    fn fill_rows(&mut self, qubo: &Qubo<T>) {
        let total = self.starts.last().copied().unwrap_or(0);

        self.neighbors.clear();
        self.neighbors.resize(total, (0, T::ZERO));
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.starts);

        for (i, j, weight) in qubo.quadratic_terms() {
            self.neighbors[self.cursor[i]] = (j, weight);
            self.cursor[i] += 1;
            self.neighbors[self.cursor[j]] = (i, weight);
            self.cursor[j] += 1;
        }
    }

    /// Tells the model which of its variables form exactly-one groups.
    ///
    /// The groups do not change the energy. [`Moves`](crate::qubo::Moves) reads them to propose
    /// moves inside and between groups. The buffers of the previous groups are reused.
    ///
    /// # Errors
    ///
    /// Returns [`GroupOutOfRange`] if a group names a variable the model does not have.
    /// The model then has no groups.
    pub fn set_groups(&mut self, groups: &Groups) -> Result<(), GroupOutOfRange> {
        if let Some(variable) = groups.first_outside(self.len()) {
            self.groups.clear();

            return Err(GroupOutOfRange {
                variable,
                variables: self.len(),
            });
        }

        self.groups.clone_from(groups);

        Ok(())
    }

    /// Returns the exactly-one groups of the variables. Empty unless set.
    #[must_use]
    pub fn groups(&self) -> &Groups {
        &self.groups
    }

    /// Returns the pair coefficient `bᵢⱼ` of the variables `i` and `j`, zero if they share
    /// no pair, and the number of row entries looked at to find it.
    ///
    /// The shorter of the two rows is searched.
    ///
    /// # Panics
    ///
    /// Panics if `i` or `j` is not a variable of the model.
    #[must_use]
    pub fn pair(&self, i: usize, j: usize) -> (T, u64) {
        let (row, other) = if self.row(i).len() <= self.row(j).len() {
            (self.row(i), j)
        } else {
            (self.row(j), i)
        };
        let weight = row
            .iter()
            .filter(|&&(neighbor, _)| neighbor == other)
            .fold(T::ZERO, |sum, &(_, weight)| sum.plus(weight));

        (weight, u64::try_from(row.len()).unwrap_or(u64::MAX))
    }

    /// Returns the number of variables.
    #[must_use]
    pub fn len(&self) -> usize {
        self.linear.len()
    }

    /// Returns `true` for a model without variables.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.linear.is_empty()
    }

    /// Returns the constant energy term.
    #[must_use]
    pub fn offset(&self) -> T {
        self.offset
    }

    /// Returns the linear coefficient of variable `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not a variable of the model.
    #[must_use]
    pub fn linear(&self, i: usize) -> T {
        self.linear[i]
    }

    /// Returns the pairs `(j, bᵢⱼ)` of variable `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not a variable of the model.
    #[must_use]
    pub fn row(&self, i: usize) -> &[(usize, T)] {
        &self.neighbors[self.starts[i]..self.starts[i + 1]]
    }

    /// Returns the local field of variable `i` under `x`: `aᵢ + Σⱼ bᵢⱼ·xⱼ`.
    ///
    /// Setting `xᵢ` adds the field to the energy; clearing it removes the field.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not a variable of the model or `x` is shorter than the model.
    #[must_use]
    pub fn field(&self, i: usize, x: &[bool]) -> T {
        self.row(i)
            .iter()
            .filter(|&&(j, _)| x[j])
            .fold(self.linear[i], |sum, &(_, weight)| sum.plus(weight))
    }

    /// Returns the energy of `x`, with each pair counted once. Exact for [`i64`].
    ///
    /// Equals [`Qubo::energy`] for [`i64`]. For [`f64`] the order of summation differs, so
    /// the last bits can differ.
    ///
    /// # Panics
    ///
    /// Panics if `x` is shorter than the model.
    #[must_use]
    pub fn energy(&self, x: &[bool]) -> T {
        (0..self.len())
            .filter(|&i| x[i])
            .fold(self.offset, |sum, i| sum.plus(self.upper_field(i, x)))
    }

    /// Returns the linear term of `i` plus its pairs with set variables `j > i`.
    fn upper_field(&self, i: usize, x: &[bool]) -> T {
        self.row(i)
            .iter()
            .filter(|&&(j, _)| j > i && x[j])
            .fold(self.linear[i], |sum, &(_, weight)| sum.plus(weight))
    }

    /// Returns a hot and a cold temperature that fit the coefficients of the model.
    ///
    /// - hot: the largest possible flip delta is accepted with probability 1/2;
    /// - cold: a worsening by the smallest energy step is accepted with probability 1/100.
    ///   The smallest step is the smallest nonzero coefficient magnitude and, on a model
    ///   with [`groups`](Self::groups), the smallest nonzero difference between the linear
    ///   coefficients of two members of a group: what moving the choice of a group costs.
    ///
    /// Without groups these are the temperatures of the inverse-temperature range that
    /// `planning_qubo::Schedule::from_model` uses, so both samplers anneal over the same
    /// range by default. For a model without nonzero coefficients both values are 1.
    ///
    /// The groups matter for an encoded constraint with a large penalty weight. The penalty
    /// is folded into the linear coefficients of its variables, so their magnitudes are of
    /// the order of the weight, while the costs that tell two choices apart are the much
    /// smaller differences between them.
    #[must_use]
    pub fn temperature_range(&self) -> (f64, f64) {
        let largest = (0..self.len())
            .map(|i| self.largest_flip_delta(i))
            .fold(0.0, f64::max);
        let smallest = self.smallest_nonzero_magnitude();

        if largest <= 0.0 || !smallest.is_finite() {
            return (1.0, 1.0);
        }

        (largest / LN_2, smallest / LN_100)
    }

    /// Returns a hot and a cold temperature for the ladder of a parallel-tempering run.
    ///
    /// - hot: a worsening by the largest single coefficient magnitude is accepted with
    ///   probability 1/2;
    /// - cold: as in [`temperature_range`](Self::temperature_range), groups included.
    ///
    /// The hot end is much cooler than that of an annealing schedule on purpose. An
    /// annealing run passes through its hot temperatures once; a ladder keeps a replica at
    /// each of them for the whole run. A rung at which every flip is accepted is a random
    /// walk that the cold rungs cannot use, so the ladder ends where one penalty term of an
    /// encoded constraint can just be crossed. For a model without nonzero coefficients
    /// both values are 1.
    #[must_use]
    pub fn ladder_range(&self) -> (f64, f64) {
        let largest = self.coefficient_magnitudes().fold(0.0, f64::max);
        let smallest = self.smallest_nonzero_magnitude();

        if largest <= 0.0 || !smallest.is_finite() {
            return (1.0, 1.0);
        }

        (largest / LN_2, smallest / LN_100)
    }

    /// Returns the magnitude of every linear and pair coefficient, pairs twice.
    fn coefficient_magnitudes(&self) -> impl Iterator<Item = f64> + '_ {
        let pairs = self.neighbors.iter().map(|&(_, weight)| weight);

        self.linear
            .iter()
            .copied()
            .chain(pairs)
            .map(|value| value.to_f64().abs())
    }

    /// Returns an upper bound on the flip delta magnitude of variable `i`: `|aᵢ| + Σⱼ |bᵢⱼ|`.
    fn largest_flip_delta(&self, i: usize) -> f64 {
        self.row(i)
            .iter()
            .fold(self.linear[i].to_f64().abs(), |sum, &(_, weight)| {
                sum + weight.to_f64().abs()
            })
    }

    /// Returns the smallest nonzero coefficient magnitude or linear difference inside a
    /// group, or infinity if all are zero.
    fn smallest_nonzero_magnitude(&self) -> f64 {
        self.coefficient_magnitudes()
            .chain(self.group_differences())
            .filter(|&magnitude| magnitude > 0.0)
            .fold(f64::INFINITY, f64::min)
    }

    /// Returns the magnitude of the difference between the linear coefficients of every
    /// two members of every group.
    fn group_differences(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.groups.len()).flat_map(move |group| {
            let members = self.groups.group(group);

            members.iter().enumerate().flat_map(move |(index, &first)| {
                members[..index].iter().map(move |&second| {
                    (self.linear[first].to_f64() - self.linear[second].to_f64()).abs()
                })
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use planning_qubo::Qubo;

    use super::Model;
    use crate::qubo::Groups;

    /// A small model with linear terms, three pairs and an offset.
    fn qubo() -> Qubo<i64> {
        let mut qubo = Qubo::new(3);
        qubo.add_offset(7);
        qubo.add_linear(0, 2);
        qubo.add_linear(2, -1);
        qubo.add_quadratic(0, 1, -3);
        qubo.add_quadratic(1, 2, 4);
        qubo.add_quadratic(0, 2, 5);

        qubo
    }

    /// The energy equals the model energy, and each field is the energy gained by setting
    /// its variable.
    #[test]
    fn energy_and_fields_match_the_qubo() {
        let qubo = qubo();
        let model = Model::from(&qubo);

        for bits in 0..8_u8 {
            let x: [bool; 3] = core::array::from_fn(|i| bits >> i & 1 == 1);
            assert_eq!(model.energy(&x), qubo.energy(&x));

            for i in 0..3 {
                let (mut cleared, mut set) = (x, x);
                cleared[i] = false;
                set[i] = true;

                assert_eq!(
                    model.field(i, &x),
                    qubo.energy(&set) - qubo.energy(&cleared)
                );
            }
        }
    }

    /// A rebuild replaces the previous model completely.
    #[test]
    fn rebuild_replaces_the_previous_model() {
        let mut model = Model::from(&qubo());
        let mut other = Qubo::new(2);
        other.add_quadratic(0, 1, 9);

        model.rebuild(&other);

        assert_eq!(model, Model::from(&other));
        assert_eq!(model.len(), 2);
        assert_eq!(model.row(0), [(1, 9)]);
    }

    /// The temperature range spans the largest flip delta and the smallest coefficient.
    #[test]
    fn temperature_range_follows_the_coefficients() {
        let (hot, cold) = Model::from(&qubo()).temperature_range();

        // Variable 0: |2| + |-3| + |5| = 10 is the largest bound; 1 is the smallest weight.
        assert!((hot - 10.0 / core::f64::consts::LN_2).abs() < 1.0e-12);
        assert!((cold - 1.0 / 100.0_f64.ln()).abs() < 1.0e-12);
        let (ladder_hot, ladder_cold) = Model::from(&qubo()).ladder_range();
        assert!((ladder_hot - 5.0 / core::f64::consts::LN_2).abs() < 1.0e-12);
        assert!((ladder_cold - cold).abs() < 1.0e-12);

        assert!(Model::<i64>::new().is_empty());

        // Linear coefficients -40 and -37 in one group: the step between them is 3, but
        // the smallest coefficient magnitude of the model is 37.
        let mut qubo = Qubo::<i64>::new(2);
        qubo.add_linear(0, -40);
        qubo.add_linear(1, -37);
        qubo.add_quadratic(0, 1, 80);
        qubo.add_offset(40);
        let mut grouped = Model::from(&qubo);
        let mut groups = Groups::new();
        groups.push(&[0, 1]);
        grouped.set_groups(&groups).expect("variables of the model");

        let (_, ungrouped_cold) = Model::from(&qubo).temperature_range();
        let (_, grouped_cold) = grouped.temperature_range();
        assert!((ungrouped_cold - 37.0 / 100.0_f64.ln()).abs() < 1.0e-12);
        assert!((grouped_cold - 3.0 / 100.0_f64.ln()).abs() < 1.0e-12);
        assert!((grouped.ladder_range().1 - grouped_cold).abs() < 1.0e-12);

        groups.push(&[2]);
        assert!(grouped.set_groups(&groups).is_err());
        assert!(grouped.groups().is_empty());
        assert_eq!(Model::<f64>::new().ladder_range(), (1.0, 1.0));
        assert_eq!(Model::<f64>::new().temperature_range(), (1.0, 1.0));
    }
}
