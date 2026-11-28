//! The ArrayFire path: one dense matrix product per batch, on whatever device is active.

use arrayfire::{Array, Dim4, MatProp, add, matmul, mul, sum};
use planning_qubo::Coefficient;
use temper_san::qubo::Model;

use crate::batch::{check_energies, check_fields};
use crate::cpu::to_f32;
use crate::{BatchEnergy, Replicas};

/// Evaluates a batch of replicas as one dense matrix product on an ArrayFire device.
///
/// The model lives on the device as a dense `n × n` pair matrix and two `n × 1` columns.
/// Each call uploads the replicas as an `n × R` matrix, computes `B X` once and derives
/// the fields and the energies from it, then downloads the results:
///
/// ```mermaid
/// flowchart LR
///     X["Replicas (host, n × R)"] -->|upload| DX[X]
///     B["pairs B (device, n × n)"] --> P["B X (matmul)"]
///     DX --> P
///     P -->|"+ a"| H["fields H"]
///     P -->|"+ 2a, · X, column sums"| S["½ Σ"]
///     H -->|download| HF[fields]
///     S -->|"download, + c"| E[energies]
/// ```
///
/// The cost of a batch is `n² R` multiply-adds plus the transfers, whatever the density of
/// the model: a sparse model pays for the zeros the CPU path skips.
///
/// # Devices
///
/// ArrayFire picks the backend (CPU, CUDA, OpenCL) and device per thread, with
/// [`arrayfire::set_backend`] and [`arrayfire::set_device`]. A backend instance belongs
/// to the device that was active when it was created; use it on that device only.
///
/// # Panics
///
/// The [`BatchEnergy`] methods panic on replicas or buffers that do not fit the model, as
/// that trait documents. ArrayFire also reports device errors, such as running out of
/// device memory, through its error handler, which panics by default, with ArrayFire's
/// own message. Every method can therefore also panic on a device error.
pub struct ArrayFire {
    /// The number of variables `n` of the model.
    variables: usize,
    /// The pair matrix `B`, dense `n × n`, symmetric with a zero diagonal.
    pairs: Array<f32>,
    /// The linear terms `a`, `n × 1`.
    linear: Array<f32>,
    /// Twice the linear terms, `n × 1`, for the energies.
    doubled: Array<f32>,
    /// The constant energy term `c`.
    offset: f32,
}

impl ArrayFire {
    /// Copies `model` to the active ArrayFire device as dense matrices.
    ///
    /// The pair matrix takes `4 n²` bytes of device memory.
    ///
    /// # Panics
    ///
    /// Panics on a device error, for example if the matrix does not fit.
    #[must_use]
    pub fn new<T: Coefficient>(model: &Model<T>) -> Self {
        let variables = model.len();
        // ArrayFire has no empty arrays. A model without variables stores one zero
        // variable, which no evaluation reads.
        let stored = variables.max(1);
        let mut linear = vec![0.0; stored];

        for (i, value) in linear.iter_mut().enumerate().take(variables) {
            *value = to_f32(model.linear(i));
        }

        let doubled: Vec<f32> = linear.iter().map(|value| 2.0 * value).collect();

        Self {
            variables,
            pairs: Array::new(&dense_pairs(model, stored), dims(stored, stored)),
            linear: Array::new(&linear, dims(stored, 1)),
            doubled: Array::new(&doubled, dims(stored, 1)),
            offset: to_f32(model.offset()),
        }
    }

    /// Uploads `replicas` and returns them with `B X`.
    fn upload_and_multiply(&self, replicas: &Replicas) -> (Array<f32>, Array<f32>) {
        let states = Array::new(replicas.values(), dims(self.variables, replicas.count()));
        let product = matmul(&self.pairs, &states, MatProp::NONE, MatProp::NONE);

        (states, product)
    }

    /// Downloads the half sums `½ Σᵢ Xᵢᵣ (2aᵢ + (B X)ᵢᵣ)` into `energies` and adds the offset.
    fn energies_from(&self, states: &Array<f32>, product: &Array<f32>, energies: &mut [f32]) {
        let sums = sum(&mul(states, &add(product, &self.doubled, true), false), 0);
        sums.host(energies);

        for energy in energies.iter_mut() {
            *energy = self.offset + 0.5 * *energy;
        }
    }
}

impl BatchEnergy for ArrayFire {
    fn variables(&self) -> usize {
        self.variables
    }

    fn energies(&mut self, replicas: &Replicas, energies: &mut [f32]) {
        check_energies(self.variables, replicas, energies);

        if replicas.count() == 0 || self.variables == 0 {
            energies.fill(self.offset);
            return;
        }

        let (states, product) = self.upload_and_multiply(replicas);
        self.energies_from(&states, &product, energies);
    }

    fn fields(&mut self, replicas: &Replicas, fields: &mut [f32], energies: &mut [f32]) {
        check_fields(self.variables, replicas, fields, energies);

        if replicas.count() == 0 || self.variables == 0 {
            energies.fill(self.offset);
            return;
        }

        let (states, product) = self.upload_and_multiply(replicas);
        add(&product, &self.linear, true).host(fields);
        self.energies_from(&states, &product, energies);
    }
}

impl core::fmt::Debug for ArrayFire {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ArrayFire")
            .field("variables", &self.variables)
            .field("offset", &self.offset)
            .finish_non_exhaustive()
    }
}

/// Returns the pair matrix of `model` as a dense column-major `stored × stored` matrix.
///
/// `stored` is at least the number of variables; rows and columns past them are zero.
fn dense_pairs<T: Coefficient>(model: &Model<T>, stored: usize) -> Vec<f32> {
    let mut dense = vec![0.0; stored * stored];

    for i in 0..model.len() {
        for &(j, weight) in model.row(i) {
            dense[i + j * stored] += to_f32(weight);
        }
    }

    dense
}

/// Returns the ArrayFire dimensions of a `rows × columns` matrix.
fn dims(rows: usize, columns: usize) -> Dim4 {
    Dim4::new(&[as_dim(rows), as_dim(columns), 1, 1])
}

/// Returns a length as an ArrayFire dimension.
fn as_dim(length: usize) -> u64 {
    u64::try_from(length).expect("a length fits in 64 bits")
}
