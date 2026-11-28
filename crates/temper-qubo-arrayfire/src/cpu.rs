//! The CPU path: one sparse row walk per replica, on the model of `temper_san::qubo`.

use core::borrow::Borrow;

use planning_qubo::Coefficient;
use temper_san::qubo::Model;

use crate::batch::{check_energies, check_fields};
use crate::{BatchEnergy, Replicas};

/// Evaluates replicas one after the other on the compressed rows of a [`Model`].
///
/// For each replica, the fields start at the linear terms, and every set variable adds its
/// row to the fields of its neighbors. That touches each pair of a set variable once from
/// each end, without a branch per pair entry, so the cost of a batch is the number of
/// replicas times about half the pair entries, on one thread. It is the baseline the
/// [`ArrayFire`](crate::ArrayFire) backend is measured against.
///
/// `QuboState` in `temper_san::qubo` computes the same fields the other way round, one row sum
/// per variable with a test of every neighbor; that gather is the slower of the two on
/// random assignments, and the `break_even` example times both.
///
/// `M` is how the backend refers to the model, as for
/// [`QuboState`](temper_san::qubo::QuboState): an owned [`Model`], a reference or an `Arc`.
///
/// # Examples
///
/// ```
/// use planning_qubo::Qubo;
/// use temper_san::qubo::Model;
/// use temper_qubo_arrayfire::{BatchEnergy, Cpu, Replicas};
///
/// let mut qubo = Qubo::<i64>::new(2);
/// qubo.add_linear(0, -2);
/// qubo.add_quadratic(0, 1, 5);
///
/// let mut cpu = Cpu::new(Model::from(&qubo));
/// let replicas = Replicas::from_bits(2, [&[true, false][..], &[true, true][..]]);
/// let mut energies = [0.0; 2];
/// cpu.energies(&replicas, &mut energies);
///
/// assert_eq!(energies, [-2.0, 3.0]);
/// ```
#[derive(Debug, Clone)]
pub struct Cpu<T, M = Model<T>> {
    /// The model every replica belongs to.
    model: M,
    /// Scratch space: the assignment of the replica being evaluated. As long as the model.
    bits: Vec<bool>,
    /// Scratch space: the exact local fields of the loaded assignment. As long as the model.
    fields: Vec<T>,
}

impl<T: Coefficient, M: Borrow<Model<T>>> Cpu<T, M> {
    /// Creates the backend for `model`.
    #[must_use]
    pub fn new(model: M) -> Self {
        let variables = model.borrow().len();

        Self {
            model,
            bits: vec![false; variables],
            fields: vec![T::ZERO; variables],
        }
    }

    /// Loads replica `replica`, computes its exact fields and returns its energy.
    fn evaluate(&mut self, replicas: &Replicas, replica: usize) -> f32 {
        self.load(replicas, replica);
        self.scatter_rows();

        self.energy_of_loaded()
    }

    /// Copies replica `replica` into the scratch assignment.
    fn load(&mut self, replicas: &Replicas, replica: usize) {
        for (bit, &value) in self.bits.iter_mut().zip(replicas.replica(replica)) {
            *bit = value > 0.5;
        }
    }

    /// Computes the fields of the loaded assignment: the linear terms, plus the row of
    /// every set variable.
    fn scatter_rows(&mut self) {
        let model = self.model.borrow();

        for (i, field) in self.fields.iter_mut().enumerate() {
            *field = model.linear(i);
        }

        for j in (0..model.len()).filter(|&j| self.bits[j]) {
            for &(i, weight) in model.row(j) {
                self.fields[i] = self.fields[i].plus(weight);
            }
        }
    }

    /// Returns the energy of the loaded assignment from its fields.
    ///
    /// The energy is `c + Σᵢ xᵢ aᵢ + ½ Σᵢ xᵢ (hᵢ − aᵢ)`: the field `hᵢ` holds each pair of a
    /// set variable once from each end. Both sums are exact in `T`.
    fn energy_of_loaded(&self) -> f32 {
        let model = self.model.borrow();
        let (mut linear, mut pairs) = (model.offset(), T::ZERO);

        for i in (0..model.len()).filter(|&i| self.bits[i]) {
            linear = linear.plus(model.linear(i));
            pairs = pairs.plus(self.fields[i].minus(model.linear(i)));
        }

        to_f32(linear.to_f64() + 0.5 * pairs.to_f64())
    }
}

impl<T: Coefficient, M: Borrow<Model<T>>> BatchEnergy for Cpu<T, M> {
    fn variables(&self) -> usize {
        self.model.borrow().len()
    }

    fn energies(&mut self, replicas: &Replicas, energies: &mut [f32]) {
        check_energies(self.variables(), replicas, energies);

        for (replica, energy) in energies.iter_mut().enumerate() {
            *energy = self.evaluate(replicas, replica);
        }
    }

    fn fields(&mut self, replicas: &Replicas, fields: &mut [f32], energies: &mut [f32]) {
        let variables = self.variables();
        check_fields(variables, replicas, fields, energies);

        for (replica, energy) in energies.iter_mut().enumerate() {
            *energy = self.evaluate(replicas, replica);

            let column = &mut fields[replica * variables..(replica + 1) * variables];

            for (field, &exact) in column.iter_mut().zip(&self.fields) {
                *field = to_f32(exact);
            }
        }
    }
}

/// Returns a coefficient as the nearest `f32`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the batched results are f32 by design; see BatchEnergy"
)]
pub(crate) fn to_f32<T: Coefficient>(value: T) -> f32 {
    value.to_f64() as f32
}
