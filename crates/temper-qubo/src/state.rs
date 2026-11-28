//! An assignment of a QUBO model as a problem the annealer can drive.

use alloc::vec::Vec;
use core::borrow::Borrow;
use core::marker::PhantomData;

use planning_qubo::Coefficient;
use rand_core::Rng;
use temper_san::{Energy, Evaluation, ReversibleProblem, Snapshot};

use crate::{Model, Move};

/// One assignment of the variables of a [`Model`], with a cached local field per variable.
///
/// The state is a [`ReversibleProblem`] whose move is a [`Move`]: one bit to flip, or up to
/// four at once, so the
/// [`Annealer`](temper_san::Annealer) and
/// [`ParallelTempering`](temper_san::ParallelTempering) run on it as they are.
///
/// # Why the fields are cached
///
/// The energy change of flipping `xᵢ` is plus or minus the local field `aᵢ + Σⱼ bᵢⱼ·xⱼ`. The
/// state keeps that field for every variable. Evaluating a flip is then one lookup, and
/// only an *accepted* flip walks the row of its variable to update the neighbors' fields.
/// Late in an annealing run most proposals are rejected, and a rejected proposal costs the
/// same whether the variable has two neighbors or two thousand. The evaluation of a
/// single flip therefore reports one work unit.
///
/// A move of several variables also needs the pair coefficient of every two of them,
/// which is looked up in the shorter of their two rows. Its evaluation reports one work
/// unit per variable and one per row entry it looked at.
///
/// # Sharing the model
///
/// `M` is how the state refers to its model: anything that borrows a [`Model`]. The default
/// owns its own copy, which suits a single annealing run. The replicas of a
/// parallel-tempering run share one model through `&Model<T>` or `Arc<Model<T>>`.
///
/// # Examples
///
/// ```
/// use planning_qubo::Qubo;
/// use temper_qubo::{Flips, Model, QuboState};
/// use temper_san::rng::Xoshiro256PlusPlus;
/// use temper_san::{Annealer, Budget, FixedGeometric, Symmetric};
///
/// // Two variables that must not both be set, each with a reward for being set.
/// let mut qubo = Qubo::<i64>::new(2);
/// qubo.add_linear(0, -2);
/// qubo.add_linear(1, -3);
/// qubo.add_quadratic(0, 1, 10);
///
/// let model = Model::from(&qubo);
/// let mut state = QuboState::new(&model);
/// let mut flips = Symmetric(Flips::in_order());
/// let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
///
/// let cooling = FixedGeometric::from_f64(8.0, 0.95)?;
/// let mut annealer = Annealer::new(cooling, &state)?;
/// annealer.advance(&mut state, &mut flips, &mut rng, &mut Budget::Steps(200))?;
///
/// // The best assignment sets the second variable only.
/// assert_eq!(annealer.state().best_energy, -3);
/// assert_eq!(state.bits().len(), 2);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct QuboState<T, M = Model<T>> {
    /// The model this state belongs to.
    model: M,
    /// The value of each variable. As long as the model.
    bits: Vec<bool>,
    /// The local field `aᵢ + Σⱼ bᵢⱼ·xⱼ` of each variable under `bits`. As long as the model.
    fields: Vec<T>,
    /// Marks `T` as the coefficient type of the model.
    coefficient: PhantomData<T>,
}

impl<T: Coefficient, M: Borrow<Model<T>>> QuboState<T, M> {
    /// Creates the state with every variable cleared.
    #[must_use]
    pub fn new(model: M) -> Self {
        let mut state = Self {
            model,
            bits: Vec::new(),
            fields: Vec::new(),
            coefficient: PhantomData,
        };
        state.clear();

        state
    }

    /// Returns the model of this state.
    #[must_use]
    pub fn model(&self) -> &Model<T> {
        self.model.borrow()
    }

    /// Returns the value of each variable, by index.
    #[must_use]
    pub fn bits(&self) -> &[bool] {
        &self.bits
    }

    /// Clears every variable, and adapts the buffers to the size of the model.
    pub fn clear(&mut self) {
        self.bits.clear();
        self.bits.resize(self.model.borrow().len(), false);
        self.refresh_fields();
    }

    /// Replaces the assignment with `bits`.
    ///
    /// An annealer that tracks this state must be told with its `resync`.
    ///
    /// # Panics
    ///
    /// Panics if `bits` does not have one value per variable.
    pub fn set_bits(&mut self, bits: &[bool]) {
        assert_eq!(
            bits.len(),
            self.model.borrow().len(),
            "the assignment length must equal the number of variables"
        );

        self.bits.copy_from_slice(bits);
        self.refresh_fields();
    }

    /// Replaces the assignment with uniform random bits, 64 variables per draw.
    ///
    /// An annealer that tracks this state must be told with its `resync`.
    pub fn randomize<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let mut word = 0_u64;

        for (index, bit) in self.bits.iter_mut().enumerate() {
            if index % 64 == 0 {
                word = rng.next_u64();
            }

            *bit = word >> (index % 64) & 1 == 1;
        }

        self.refresh_fields();
    }

    /// Replaces the model, and clears every variable.
    ///
    /// Returns the previous model handle.
    pub fn rebind(&mut self, model: M) -> M {
        let previous = core::mem::replace(&mut self.model, model);
        self.clear();

        previous
    }

    /// Recomputes every local field from the assignment.
    fn refresh_fields(&mut self) {
        let model = self.model.borrow();

        self.fields.clear();
        self.fields
            .extend((0..model.len()).map(|i| model.field(i, &self.bits)));
    }
}

impl<T: Coefficient> QuboState<T> {
    /// Gives access to the owned model, to load another one into it.
    ///
    /// The state is cleared when the access ends, because its fields describe the old
    /// model.
    pub fn with_model<O>(&mut self, edit: impl FnOnce(&mut Model<T>) -> O) -> O {
        let output = edit(&mut self.model);
        self.clear();

        output
    }
}

impl<T: Coefficient, M: Borrow<Model<T>>> QuboState<T, M> {
    /// Returns the energy change of flipping `variable` alone, from its cached field.
    #[inline]
    fn flip_delta(&self, variable: usize) -> T {
        let field = self.fields[variable];

        if self.bits[variable] {
            <T as Coefficient>::ZERO.minus(field)
        } else {
            field
        }
    }

    /// Returns what flipping `first` and `second` together changes beyond their two
    /// single flips: their pair coefficient, added if both move in the same direction and
    /// removed otherwise. The second value is the number of row entries looked at.
    fn joint_delta(&self, first: usize, second: usize) -> (T, u64) {
        let (weight, scanned) = self.model.borrow().pair(first, second);

        if self.bits[first] == self.bits[second] {
            (weight, scanned)
        } else {
            (<T as Coefficient>::ZERO.minus(weight), scanned)
        }
    }

    /// Flips `variable` and updates the fields of its neighbors.
    fn flip(&mut self, variable: usize) {
        let set = !self.bits[variable];
        self.bits[variable] = set;

        for &(neighbor, weight) in self.model.borrow().row(variable) {
            let field = self.fields[neighbor];

            self.fields[neighbor] = if set {
                field.plus(weight)
            } else {
                field.minus(weight)
            };
        }
    }
}

impl<T: Coefficient + Energy, M: Borrow<Model<T>>> ReversibleProblem for QuboState<T, M> {
    /// The variables to flip.
    type Move = Move;
    /// The variables that were flipped; flipping them again restores the state.
    type Undo = Move;
    type Energy = T;

    /// Evaluates the model for the current assignment from scratch.
    fn energy(&self) -> T {
        self.model.borrow().energy(&self.bits)
    }

    /// Returns the energy change of flipping the variables of `change` together.
    ///
    /// For one variable this reads its cached field. For more, the pair coefficient of
    /// every two of them is looked up as well.
    ///
    /// # Panics
    ///
    /// Panics if `change` names a variable outside the model.
    fn evaluate(&self, change: &Move) -> Evaluation<T> {
        let variables = change.variables();

        if let &[variable] = variables {
            return Evaluation::new(self.flip_delta(variable));
        }

        let mut delta = <T as Coefficient>::ZERO;
        let mut work_units = 0_u64;

        for (index, &variable) in variables.iter().enumerate() {
            delta = delta.plus(self.flip_delta(variable));
            work_units += 1;

            for &earlier in &variables[..index] {
                let (joint, scanned) = self.joint_delta(earlier, variable);
                delta = delta.plus(joint);
                work_units = work_units.saturating_add(scanned);
            }
        }

        Evaluation::with_work(delta, work_units.max(1))
    }

    /// Flips the variables of `change` and updates the fields of their neighbors.
    #[inline]
    fn apply(&mut self, change: &Move, _delta: T) -> Move {
        for &variable in change.variables() {
            self.flip(variable);
        }

        *change
    }

    fn undo(&mut self, change: Move) {
        let _redo = self.apply(&change, <T as Coefficient>::ZERO);
    }
}

impl<T: Coefficient, M: Borrow<Model<T>>> Snapshot for QuboState<T, M> {
    type Snapshot = [bool];

    /// Copies the assignment into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not have one value per variable.
    fn snapshot_into(&self, out: &mut [bool]) {
        out.copy_from_slice(&self.bits);
    }

    /// Replaces the assignment with `snapshot` and recomputes the fields.
    ///
    /// # Panics
    ///
    /// Panics if `snapshot` does not have one value per variable.
    fn restore_from(&mut self, snapshot: &[bool]) {
        self.set_bits(snapshot);
    }
}

#[cfg(test)]
mod tests {
    use planning_qubo::Qubo;
    use temper_san::rng::SplitMix64;
    use temper_san::{ReversibleProblem, contract};

    use super::QuboState;
    use crate::{Model, Move};

    /// Number of variables: more than one 64-bit word, and not a multiple of one.
    const VARIABLES: usize = 70;

    /// A chain of `VARIABLES` variables with distinct linear and pair coefficients.
    fn chain() -> Model<i64> {
        let mut qubo = Qubo::new(VARIABLES);

        for i in 0..VARIABLES {
            qubo.add_linear(i, i64::try_from(i).unwrap() - 30);
        }

        for i in 1..VARIABLES {
            qubo.add_quadratic(i - 1, i, 7 - i64::try_from(i % 5).unwrap());
        }

        Model::from(&qubo)
    }

    /// Randomizing takes bit `i % 64` of one generator word per 64 variables, in order.
    #[test]
    fn randomize_spends_one_word_per_64_variables() {
        let mut state = QuboState::new(chain());
        let mut reference = SplitMix64::new(11);
        let words = [reference.next(), reference.next()];

        state.randomize(&mut SplitMix64::new(11));

        for (index, &bit) in state.bits().iter().enumerate() {
            assert_eq!(
                bit,
                words[index / 64] >> (index % 64) & 1 == 1,
                "bit {index}"
            );
        }

        assert!(state.bits().iter().any(|&bit| bit));
        assert!(state.bits().iter().any(|&bit| !bit));
    }

    /// The fields follow a randomized assignment, so deltas stay exact afterwards.
    #[test]
    fn randomize_refreshes_the_fields() {
        let mut state = QuboState::new(chain());
        state.randomize(&mut SplitMix64::new(3));

        for variable in 0..VARIABLES {
            assert_eq!(
                contract::delta_residual(&mut state, &Move::flip(variable)),
                0
            );
        }

        assert_eq!(
            ReversibleProblem::energy(&state),
            state.model().energy(state.bits())
        );
    }

    /// A move of several variables is charged one unit per variable plus every row entry
    /// it scans for their pair coefficients.
    #[test]
    fn multi_flips_charge_each_variable_and_every_scan() {
        let state = QuboState::new(chain());
        let change = Move::of(&[0, 2, 5]).unwrap();
        let scanned: u64 = [(0, 2), (0, 5), (2, 5)]
            .iter()
            .map(|&(first, second)| state.model().pair(first, second).1)
            .sum();

        assert_eq!(
            ReversibleProblem::evaluate(&state, &change).work_units,
            3 + scanned
        );
    }
}
