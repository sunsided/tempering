//! Simulated quantum annealing: path-integral Monte Carlo of a transverse-field Ising model.
//!
//! Quantum annealing lowers a transverse field `Γ` that lets spins tunnel through energy
//! barriers instead of climbing them. Its classical simulation (Santoro, Martoňák and
//! Tosatti) maps the quantum system onto `P` coupled copies of the classical spins, the
//! Trotter slices. Spin `i` of slice `k` is coupled ferromagnetically to spin `i` of the
//! neighbouring slices `k ± 1` (periodically) with strength
//!
//! `K(Γ) = −½ ln tanh(Γ / (P T))`,
//!
//! which is weak while `Γ` is large, so the slices explore independently, and grows
//! without bound as `Γ → 0`, so the slices are forced to agree. The weight of a
//! configuration is `exp(−Σₖ E(σᵏ) / (P T) + K Σₖ Σᵢ σᵢᵏ σᵢᵏ⁺¹)`; Metropolis single-spin
//! flips sample it. Optional global moves flip one spin in all slices at once, which
//! leaves the inter-slice term unchanged.
//!
//! This is a quantum-*inspired* classical heuristic. It needs no quantum hardware and
//! claims no quantum speed-up; on rugged landscapes with tall, thin barriers it can beat
//! thermal annealing because the slices cross barriers collectively.
//!
//! The classical energy is `E(s) = Σᵢ hᵢ sᵢ + Σ_{i<j} Jᵢⱼ sᵢ sⱼ` over spins `sᵢ ∈ {−1, +1}`,
//! described by an [`Ising`] model. [`SparseIsing`] holds one in caller-provided compressed
//! rows, and [`ising_from_qubo`] converts a QUBO into one. All state lives in
//! caller-provided slices: `P · n` spins and `P · n` cached local fields.

use rand_core::Rng;
use temper_core::{Budget, Error, Progress, StopReason, Work};
use temper_moves::Float;
use temper_moves::index::below;
use temper_san::{Schedule, decide};

/// A classical Ising model over spins `sᵢ ∈ {−1, +1}`.
///
/// Its energy is `Σᵢ hᵢ sᵢ + Σ_{i<j} Jᵢⱼ sᵢ sⱼ`. Every coupling is listed in the rows of
/// both of its spins, with the same strength, and no spin is coupled to itself.
pub trait Ising<F> {
    /// Returns the number of spins.
    fn spins(&self) -> usize;

    /// Returns the bias `hᵢ` of spin `i`.
    fn bias(&self, i: usize) -> F;

    /// Returns the couplings `(j, Jᵢⱼ)` of spin `i`.
    fn couplings(&self, i: usize) -> impl Iterator<Item = (usize, F)> + '_;

    /// Returns the number of couplings of spin `i`.
    fn degree(&self, i: usize) -> usize {
        self.couplings(i).count()
    }
}

/// An Ising model in compressed sparse rows over caller-provided slices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseIsing<'a, F> {
    /// Bias of each spin.
    bias: &'a [F],
    /// Row `i` is `couplings[starts[i]..starts[i + 1]]`. One entry per spin, plus one.
    starts: &'a [usize],
    /// The couplings `(j, Jᵢⱼ)` of each row, rows in spin order.
    couplings: &'a [(usize, F)],
}

impl<'a, F: Float> SparseIsing<'a, F> {
    /// Creates the model from its biases and compressed rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `starts` does not have one entry more than
    /// `bias`, does not start at zero, decreases, does not end at the number of
    /// couplings, or a coupling refers to a spin that does not exist or to its own row.
    pub fn new(
        bias: &'a [F],
        starts: &'a [usize],
        couplings: &'a [(usize, F)],
    ) -> Result<Self, Error> {
        let shaped = starts.len() == bias.len() + 1
            && starts.first() == Some(&0)
            && starts.last() == Some(&couplings.len())
            && starts.windows(2).all(|pair| pair[0] <= pair[1]);

        if !shaped {
            return Err(Error::InvalidParameter);
        }

        let model = Self {
            bias,
            starts,
            couplings,
        };
        let valid =
            (0..bias.len()).all(|i| model.row(i).iter().all(|&(j, _)| j < bias.len() && j != i));

        if !valid {
            return Err(Error::InvalidParameter);
        }

        Ok(model)
    }

    /// Returns the couplings of spin `i` as a slice.
    fn row(&self, i: usize) -> &'a [(usize, F)] {
        &self.couplings[self.starts[i]..self.starts[i + 1]]
    }
}

impl<F: Float> Ising<F> for SparseIsing<'_, F> {
    fn spins(&self) -> usize {
        self.bias.len()
    }

    fn bias(&self, i: usize) -> F {
        self.bias[i]
    }

    fn couplings(&self, i: usize) -> impl Iterator<Item = (usize, F)> + '_ {
        self.row(i).iter().copied()
    }

    fn degree(&self, i: usize) -> usize {
        self.starts[i + 1] - self.starts[i]
    }
}

/// Converts a QUBO in compressed rows into an Ising model with the same rows.
///
/// The QUBO energy is `Σᵢ aᵢ xᵢ + Σ_{i<j} bᵢⱼ xᵢ xⱼ` over bits `xᵢ`, with every pair listed
/// in both rows as in [`SparseIsing`]. With `xᵢ = (1 + sᵢ) / 2` it equals the Ising
/// energy with `hᵢ = aᵢ / 2 + Σⱼ bᵢⱼ / 4` and `Jᵢⱼ = bᵢⱼ / 4`, plus the returned constant.
/// `bias` and `couplings` receive the Ising model; use them with the same `starts`.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if the output slices do not match the input
/// lengths, or the rows are malformed as described at [`SparseIsing::new`].
pub fn ising_from_qubo<F: Float>(
    linear: &[F],
    starts: &[usize],
    pairs: &[(usize, F)],
    bias: &mut [F],
    couplings: &mut [(usize, F)],
) -> Result<F, Error> {
    let rows = SparseIsing::new(linear, starts, pairs)?;

    if bias.len() != linear.len() || couplings.len() != pairs.len() {
        return Err(Error::InvalidParameter);
    }

    let quarter = F::from_f64(0.25);
    let mut constant = F::ZERO;

    for (i, h) in bias.iter_mut().enumerate() {
        let row_sum = rows.row(i).iter().fold(F::ZERO, |sum, &(_, b)| sum + b);
        *h = linear[i] * F::HALF + row_sum * quarter;

        // Each pair is seen from both ends, so half of its quarter per end.
        constant = constant + linear[i] * F::HALF + row_sum * quarter * F::HALF;
    }

    for (out, &(j, b)) in couplings.iter_mut().zip(pairs) {
        *out = (j, b * quarter);
    }

    Ok(constant)
}

/// Returns the Ising energy of the spins `s`, one entry per spin.
///
/// # Panics
///
/// Panics if `s` is shorter than the model.
pub fn ising_energy<F: Float, M: Ising<F> + ?Sized>(model: &M, s: &[i8]) -> F {
    (0..model.spins()).fold(F::ZERO, |sum, i| {
        let upper = model
            .couplings(i)
            .filter(|&(j, _)| j > i)
            .fold(F::ZERO, |field, (j, coupling)| {
                field + coupling * spin(s[j])
            });

        sum + spin::<F>(s[i]) * (model.bias(i) + upper)
    })
}

/// Returns a spin as `±1` of type `F`.
fn spin<F: Float>(value: i8) -> F {
    if value > 0 { F::ONE } else { -F::ONE }
}

/// The caller-provided storage of a run with `P` Trotter slices over `n` spins.
#[derive(Debug)]
pub struct Replicas<'a, F> {
    /// Spins of all slices, slice after slice: `P · n` entries of `±1`.
    pub spins: &'a mut [i8],
    /// Scratch for the local field of every spin of every slice: `P · n` entries.
    pub fields: &'a mut [F],
    /// Receives the lowest-energy slice seen so far: `n` entries.
    pub best: &'a mut [i8],
}

/// A spin flip of one slice or of all slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flip {
    /// Spin `spin` of slice `slice`.
    Local {
        /// Index of the slice.
        slice: usize,
        /// Index of the spin.
        spin: usize,
    },
    /// Spin `spin` of every slice.
    Global {
        /// Index of the spin.
        spin: usize,
    },
}

/// The counters and energies of a simulated quantum annealing run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantumState<F, const P: usize> {
    /// Proposals processed so far.
    pub steps: u64,
    /// Accepted proposals.
    pub accepted: u64,
    /// Classical energy of each slice.
    pub energies: [F; P],
    /// Lowest classical energy any slice has reached; its spins are in the best buffer.
    pub best_energy: F,
}

/// A resumable simulated quantum annealing run with `P` Trotter slices.
///
/// The transverse field follows the schedule `S` by sweep index; one sweep is `P · n`
/// proposals, plus `n` with global moves. The run is complete after `sweeps` sweeps.
pub struct QuantumAnnealer<'a, F, S, const P: usize> {
    /// The storage.
    replicas: Replicas<'a, F>,
    /// Number of spins per slice.
    spins: usize,
    /// Physical temperature `T`. Positive and finite.
    temperature: F,
    /// Transverse field `Γ` by sweep.
    field: S,
    /// Whether global moves are mixed in.
    global: bool,
    /// Number of sweeps of the whole run.
    sweeps: u64,
    /// Counters and energies.
    state: QuantumState<F, P>,
    /// A drawn flip that did not fit into the last budget, kept for the next call.
    pending: Option<Flip>,
}

impl<'a, F: Float, S: Schedule<F>, const P: usize> QuantumAnnealer<'a, F, S, P> {
    /// Creates a run over `replicas`, whose spins hold the initial configuration of every
    /// slice.
    ///
    /// Computes every local field and slice energy once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `P` or the model is empty, a buffer has the
    /// wrong length or a spin is not `±1`; [`Error::InvalidTemperature`] if `temperature`
    /// is not positive and finite.
    pub fn new<M: Ising<F> + ?Sized>(
        model: &M,
        replicas: Replicas<'a, F>,
        temperature: F,
        field: S,
        sweeps: u64,
    ) -> Result<Self, Error> {
        let spins = model.spins();
        check_replicas::<F, P>(&replicas, spins)?;

        if !(temperature.is_finite() && temperature > F::ZERO) {
            return Err(Error::InvalidTemperature);
        }

        let mut run = Self {
            replicas,
            spins,
            temperature,
            field,
            global: false,
            sweeps,
            state: QuantumState {
                steps: 0,
                accepted: 0,
                energies: [F::ZERO; P],
                best_energy: F::INFINITY,
            },
            pending: None,
        };

        run.initialize(model);

        Ok(run)
    }

    /// Mixes global moves into the run: one in `P + 1` proposals flips a spin in every
    /// slice.
    #[must_use]
    pub const fn with_global_moves(mut self) -> Self {
        self.global = true;
        self
    }

    /// Returns the counters and energies.
    #[must_use]
    pub const fn state(&self) -> &QuantumState<F, P> {
        &self.state
    }

    /// Returns the spins of the lowest-energy slice seen so far.
    #[must_use]
    pub fn best(&self) -> &[i8] {
        self.replicas.best
    }

    /// Returns the spins of slice `slice`.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is not below `P`.
    #[must_use]
    pub fn slice(&self, slice: usize) -> &[i8] {
        &self.replicas.spins[slice * self.spins..(slice + 1) * self.spins]
    }

    /// Returns the number of proposals in one sweep.
    #[must_use]
    pub const fn sweep_len(&self) -> u64 {
        let local = (P * self.spins) as u64;

        if self.global {
            local + self.spins as u64
        } else {
            local
        }
    }

    /// Returns the sweep the next proposal belongs to.
    #[must_use]
    pub fn sweep(&self) -> u64 {
        self.state.steps / self.sweep_len().max(1)
    }

    /// Returns `true` once all sweeps are done.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.sweep() >= self.sweeps
    }

    /// Returns the inter-slice coupling `K` at the current sweep.
    #[must_use]
    pub fn coupling(&self) -> F {
        let gamma = self.field.temperature(self.sweep());
        let slices = F::from_count(P as u64);

        if gamma.is_nan() || gamma <= F::ZERO {
            return F::INFINITY;
        }

        -F::HALF * (gamma / (slices * self.temperature)).tanh().ln()
    }

    /// Processes flips until the budget or the sweep count stops the run.
    ///
    /// A local flip costs one step, one evaluation and `1 + degree` work units for the
    /// field updates it may need; a global flip `P` times as many work units. The cost is
    /// known before the flip is decided, so the budget is never overdrawn.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] only if the budget was changed during the call,
    /// which cannot happen; the signature matches the other drivers.
    pub fn advance<M, R>(
        &mut self,
        model: &M,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        M: Ising<F> + ?Sized,
        R: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() || self.spins == 0 {
                break StopReason::Completed;
            }

            let flip = match self.pending.take() {
                Some(flip) => flip,
                None => self.draw(rng),
            };
            let cost = Self::cost(model, flip);

            if !budget.can_afford(cost) {
                self.pending = Some(flip);
                break StopReason::BudgetExhausted;
            }

            self.decide(model, flip, rng);
            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Computes every local field and slice energy, and records the best slice.
    fn initialize<M: Ising<F> + ?Sized>(&mut self, model: &M) {
        for slice in 0..P {
            let offset = slice * self.spins;
            let spins = &self.replicas.spins[offset..offset + self.spins];

            for i in 0..self.spins {
                self.replicas.fields[offset + i] = model
                    .couplings(i)
                    .fold(model.bias(i), |field, (j, coupling)| {
                        field + coupling * spin(spins[j])
                    });
            }

            self.state.energies[slice] = ising_energy(model, spins);
            self.note_if_best(slice);
        }
    }

    /// Draws the next flip: its kind, slice and spin.
    fn draw<R: Rng + ?Sized>(&self, rng: &mut R) -> Flip {
        let kinds = if self.global { P + 1 } else { P };
        let slice = below(rng, kinds);
        let spin = below(rng, self.spins);

        if slice == P {
            Flip::Global { spin }
        } else {
            Flip::Local { slice, spin }
        }
    }

    /// Returns what `flip` is charged.
    fn cost<M: Ising<F> + ?Sized>(model: &M, flip: Flip) -> Work {
        let (spin, slices) = match flip {
            Flip::Local { spin, .. } => (spin, 1),
            Flip::Global { spin } => (spin, P as u64),
        };
        let per_slice = 1 + model.degree(spin) as u64;

        Work::new(1, 1, per_slice.saturating_mul(slices))
    }

    /// Decides `flip` by the Metropolis rule on the path-integral weight.
    fn decide<M, R>(&mut self, model: &M, flip: Flip, rng: &mut R)
    where
        M: Ising<F> + ?Sized,
        R: Rng + ?Sized,
    {
        let scale = F::ONE / (F::from_count(P as u64) * self.temperature);
        self.state.steps += 1;

        match flip {
            Flip::Local { slice, spin } => {
                let delta = self.classical_delta(slice, spin);
                let log_alpha = -delta * scale + self.slice_term(slice, spin);

                if decide(log_alpha, rng) {
                    self.flip(model, slice, spin, delta);
                }
            }
            Flip::Global { spin } => {
                let deltas: [F; P] =
                    core::array::from_fn(|slice| self.classical_delta(slice, spin));
                let total = deltas.iter().fold(F::ZERO, |sum, &delta| sum + delta);

                if decide(-total * scale, rng) {
                    for (slice, &delta) in deltas.iter().enumerate() {
                        self.flip(model, slice, spin, delta);
                    }
                }
            }
        }
    }

    /// Returns the classical energy change of flipping `spin` in `slice`: `−2 sᵢ fᵢ`.
    fn classical_delta(&self, slice: usize, spin_index: usize) -> F {
        let index = slice * self.spins + spin_index;

        -F::TWO * spin::<F>(self.replicas.spins[index]) * self.replicas.fields[index]
    }

    /// Returns the change of `K Σ σᵏ σᵏ⁺¹` that flipping `spin` in `slice` causes.
    ///
    /// Zero with a single slice, and when the two neighbouring slices disagree, so that an
    /// infinite coupling never meets a zero factor.
    fn slice_term(&self, slice: usize, spin_index: usize) -> F {
        if P < 2 {
            return F::ZERO;
        }

        let at = |slice: usize| self.replicas.spins[slice * self.spins + spin_index];
        let neighbours = i32::from(at((slice + P - 1) % P)) + i32::from(at((slice + 1) % P));
        let alignment = i32::from(at(slice)) * neighbours;

        match alignment.signum() {
            0 => F::ZERO,
            sign => {
                let magnitude = F::from_count(u64::from(alignment.unsigned_abs()));
                let term = F::TWO * self.coupling() * magnitude;

                if sign > 0 { -term } else { term }
            }
        }
    }

    /// Flips `spin` in `slice`, updates the fields of its neighbours, the slice energy
    /// and the best slice.
    fn flip<M: Ising<F> + ?Sized>(&mut self, model: &M, slice: usize, spin_index: usize, delta: F) {
        let offset = slice * self.spins;
        let flipped = -self.replicas.spins[offset + spin_index];
        self.replicas.spins[offset + spin_index] = flipped;

        let change = F::TWO * spin::<F>(flipped);

        for (j, coupling) in model.couplings(spin_index) {
            self.replicas.fields[offset + j] = self.replicas.fields[offset + j] + coupling * change;
        }

        self.state.energies[slice] = self.state.energies[slice] + delta;
        self.state.accepted += 1;
        self.note_if_best(slice);
    }

    /// Copies `slice` into the best buffer if its energy is a new best.
    fn note_if_best(&mut self, slice: usize) {
        if self.state.energies[slice] >= self.state.best_energy {
            return;
        }

        let offset = slice * self.spins;
        self.state.best_energy = self.state.energies[slice];
        self.replicas
            .best
            .copy_from_slice(&self.replicas.spins[offset..offset + self.spins]);
    }
}

/// Checks the buffer lengths and spin values of `replicas` for `n` spins per slice.
fn check_replicas<F, const P: usize>(replicas: &Replicas<'_, F>, n: usize) -> Result<(), Error> {
    let total = P.checked_mul(n).ok_or(Error::InvalidParameter)?;
    let shaped = P > 0
        && n > 0
        && replicas.spins.len() == total
        && replicas.fields.len() == total
        && replicas.best.len() == n;
    let spins_valid = replicas.spins.iter().all(|&s| s == 1 || s == -1);

    if shaped && spins_valid {
        Ok(())
    } else {
        Err(Error::InvalidParameter)
    }
}

#[cfg(test)]
mod tests {
    use super::{Ising, SparseIsing, ising_energy, ising_from_qubo};

    /// A ferromagnetic chain of three spins has its ground states at full alignment.
    #[test]
    fn chain_energy() {
        let bias = [0.0_f64; 3];
        let starts = [0, 1, 3, 4];
        let couplings = [(1, -1.0), (0, -1.0), (2, -1.0), (1, -1.0)];
        let model = SparseIsing::new(&bias, &starts, &couplings).unwrap();

        assert_eq!(model.degree(1), 2);
        assert_eq!(ising_energy(&model, &[1, 1, 1]), -2.0);
        assert_eq!(ising_energy(&model, &[1, -1, 1]), 2.0);
    }

    /// The QUBO conversion reproduces the QUBO energy of every assignment.
    #[test]
    fn qubo_conversion_preserves_energies() {
        let linear = [1.0_f64, -2.0, 0.5];
        let starts = [0, 2, 3, 4];
        let pairs = [(1, 3.0), (2, -1.0), (0, 3.0), (0, -1.0)];
        let mut bias = [0.0; 3];
        let mut couplings = [(0, 0.0); 4];
        let constant =
            ising_from_qubo(&linear, &starts, &pairs, &mut bias, &mut couplings).unwrap();
        let model = SparseIsing::new(&bias, &starts, &couplings).unwrap();

        for bits in 0..8_u8 {
            let x = |i: u8| f64::from((bits >> i) & 1);
            let qubo = 1.0 * x(0) - 2.0 * x(1) + 0.5 * x(2) + 3.0 * x(0) * x(1) - x(0) * x(2);
            let s: [i8; 3] = core::array::from_fn(|i| if (bits >> i) & 1 == 1 { 1 } else { -1 });

            assert!(
                (ising_energy(&model, &s) + constant - qubo).abs() < 1e-12,
                "bits {bits}"
            );
        }
    }

    /// The conversion holds on a dense QUBO whose pair weights do not sum to anything
    /// special.
    #[test]
    fn qubo_conversion_preserves_dense_energies() {
        let linear = [0.4_f64, -1.3, 2.2, -0.6];
        let pair = |i: usize, j: usize| -> f64 {
            let table = [
                [0.0, 1.5, -2.0, 0.7],
                [1.5, 0.0, 3.0, -1.1],
                [-2.0, 3.0, 0.0, 0.4],
                [0.7, -1.1, 0.4, 0.0],
            ];

            table[i][j]
        };
        let starts = [0, 3, 6, 9, 12];
        let pairs: [(usize, f64); 12] = core::array::from_fn(|entry| {
            let (i, k) = (entry / 3, entry % 3);
            let j = if k < i { k } else { k + 1 };

            (j, pair(i, j))
        });
        let mut bias = [0.0; 4];
        let mut couplings = [(0, 0.0); 12];
        let constant =
            ising_from_qubo(&linear, &starts, &pairs, &mut bias, &mut couplings).unwrap();
        let model = SparseIsing::new(&bias, &starts, &couplings).unwrap();

        for bits in 0..16_u8 {
            let x = |i: usize| f64::from((bits >> i) & 1);
            let mut qubo = (0..4).map(|i| linear[i] * x(i)).sum::<f64>();

            for i in 0..4 {
                for j in i + 1..4 {
                    qubo += pair(i, j) * x(i) * x(j);
                }
            }

            let s: [i8; 4] = core::array::from_fn(|i| if (bits >> i) & 1 == 1 { 1 } else { -1 });

            assert!(
                (ising_energy(&model, &s) + constant - qubo).abs() < 1e-12,
                "bits {bits}"
            );
        }
    }

    /// Malformed rows are refused.
    #[test]
    fn malformed_rows_are_refused() {
        let bias = [0.0_f64; 2];

        assert!(SparseIsing::new(&bias, &[0, 1], &[(1, 1.0)]).is_err());
        assert!(SparseIsing::new(&bias, &[0, 1, 1], &[(0, 1.0)]).is_err());
        assert!(SparseIsing::new(&bias, &[0, 1, 1], &[(5, 1.0)]).is_err());
    }
}
