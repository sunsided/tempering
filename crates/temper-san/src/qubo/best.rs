//! The best assignment of a sampler run.

use alloc::vec::Vec;

use planning_qubo::{Coefficient, Sample};

use crate::qubo::Model;

/// The lowest-energy assignment a run has visited, kept in the sampler's workspace.
///
/// The samplers offer the energy the engine tracks to [`improve`](Self::improve) after
/// every proposal, which copies the assignment if that energy is lower. The energy handed
/// out with a [`Sample`] is evaluated on the model instead, so it is exact for [`i64`] and
/// free of accumulated rounding for [`f64`].
#[derive(Debug, Clone)]
pub(crate) struct Best<T> {
    /// The assignment. As long as the model of the run.
    bits: Vec<bool>,
    /// The energy the engine tracked when `bits` was copied.
    energy: T,
    /// The energy of `bits` evaluated on the model; `None` until asked for since the last
    /// improvement.
    exact: Option<T>,
}

impl<T: Coefficient> Best<T> {
    /// Creates an empty record, for a model without variables.
    pub(crate) fn new() -> Self {
        Self {
            bits: Vec::new(),
            energy: T::ZERO,
            exact: None,
        }
    }

    /// Replaces the record with `bits` at the tracked energy `energy`. Reuses the buffer.
    pub(crate) fn set(&mut self, bits: &[bool], energy: T) {
        self.bits.clear();
        self.bits.extend_from_slice(bits);
        self.energy = energy;
        self.exact = None;
    }

    /// Replaces the record if `energy` is lower than the recorded one.
    pub(crate) fn improve(&mut self, bits: &[bool], energy: T) {
        if energy < self.energy {
            self.set(bits, energy);
        }
    }

    /// Borrows the best assignment with its energy under `model`.
    pub(crate) fn sample(&mut self, model: &Model<T>) -> Sample<'_, T> {
        let energy = *self.exact.get_or_insert_with(|| model.energy(&self.bits));

        Sample {
            bits: &self.bits,
            energy,
        }
    }
}
