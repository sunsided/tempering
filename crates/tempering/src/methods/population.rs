//! Population annealing: a fixed population of replicas, cooled together and resampled.
//!
//! Hukushima and Iba's method, in the fixed-size form of Machta. `N` replicas share one
//! temperature. Each stage first equilibrates every replica with `sweeps` Metropolis
//! proposals at the stage temperature. Moving to the next, colder stage then resamples the
//! population by Boltzmann weights `exp(−(β′ − β) Eᵢ)`: replicas in low-energy states are
//! copied, replicas in high-energy ones die out. Resampling is systematic, which needs one
//! random number per stage.
//!
//! Besides a low-energy population, the weights give an estimate of the free energy: the
//! sum over stages of `ln(mean weight)` estimates `ln(Z(β_k) / Z(β₀))`, see
//! [`PopulationState::ln_partition_ratio`].
//!
//! Copying a replica goes through [`Snapshot`]: the population is saved into `N`
//! caller-provided storages, then every replica is restored from the storage of its
//! ancestor. Floating-point energies only, since the weights are exponentials.

use core::borrow::BorrowMut;

use crate::moves::Float;
use crate::{
    BestTracker, Energy, EnergyOnly, HastingsProposal, Proposed, Real, Schedule, Snapshot,
    TransactionalProblem,
};
use rand_core::Rng;
use tempering_core::{Budget, Error, Progress, StopReason, Work};

use crate::methods::meter::{self, CHEAPEST};

/// The observable position of a population-annealing run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopulationState<F, const N: usize> {
    /// Index of the current stage, counted from zero.
    pub stage: u32,
    /// Proposals processed so far, over all replicas and stages.
    pub steps: u64,
    /// Accepted proposals so far.
    pub accepted: u64,
    /// Energy of each replica.
    pub energies: [F; N],
    /// Lowest energy any replica has reached.
    pub best_energy: F,
    /// Estimate of `ln(Z(β_stage) / Z(β₀))`, summed over the resampling steps so far.
    pub ln_partition_ratio: F,
    /// Number of distinct ancestors that survived the most recent resampling; `N` before
    /// the first one. A value far below `N` means the stages are too far apart.
    pub survivors: usize,
}

/// What the run is doing at the moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Equilibrating replica `replica`, which has had `done` proposals at this stage.
    Equilibrate {
        /// Index of the replica.
        replica: usize,
        /// Proposals it has had at this stage.
        done: u32,
    },
    /// Resampling into the next stage.
    Resample,
}

/// A resumable population-annealing run over `N` caller-owned replicas.
///
/// The schedule `S` gives the temperature of each stage by stage index, so every schedule
/// of `tempering` can serve; it must not reach zero within `stages`. The storages `T`
/// hold one saved state each and are used for copying replicas during resampling.
pub struct PopulationAnnealing<P, S, T, const N: usize, B = EnergyOnly>
where
    P: TransactionalProblem,
{
    /// Temperature by stage.
    schedule: S,
    /// Number of stages. Positive.
    stages: u32,
    /// Proposals per replica and stage. Positive.
    sweeps: u32,
    /// Storage for one saved state per replica.
    storages: [T; N],
    /// What to keep when a new best state is reached.
    best: B,
    /// Counters and energies.
    state: PopulationState<P::Energy, N>,
    /// The phase the next unit of work belongs to.
    phase: Phase,
    /// A drawn proposal that did not fit into the last budget, kept for the next call.
    pending: Option<Proposed<P::Move, P::Energy>>,
}

impl<P, S, T, F, const N: usize> PopulationAnnealing<P, S, T, N, EnergyOnly>
where
    P: TransactionalProblem<Energy = F> + Snapshot,
    F: Float + Energy<Temperature = F, LogProbability = F>,
    S: Schedule<F>,
    T: BorrowMut<P::Snapshot>,
{
    /// Creates a run of `stages` stages with `sweeps` proposals per replica and stage.
    ///
    /// # Errors
    ///
    /// See [`with_tracker`](Self::with_tracker).
    pub fn new(
        schedule: S,
        stages: u32,
        sweeps: u32,
        replicas: &[P; N],
        storages: [T; N],
    ) -> Result<Self, Error> {
        Self::with_tracker(schedule, stages, sweeps, replicas, storages, EnergyOnly)
    }
}

impl<P, S, T, F, const N: usize, B> PopulationAnnealing<P, S, T, N, B>
where
    P: TransactionalProblem<Energy = F> + Snapshot,
    F: Float + Energy<Temperature = F, LogProbability = F>,
    S: Schedule<F>,
    T: BorrowMut<P::Snapshot>,
    B: BestTracker<P>,
{
    /// Creates a run with a custom best-state tracker.
    ///
    /// Evaluates the energy of every replica once and records the best one.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] if `N`, `stages` or `sweeps` is zero.
    /// - [`Error::InvalidTemperature`] if a stage temperature is not positive and finite.
    /// - [`Error::NonFiniteEnergy`] if an initial energy is NaN.
    pub fn with_tracker(
        schedule: S,
        stages: u32,
        sweeps: u32,
        replicas: &[P; N],
        storages: [T; N],
        mut best: B,
    ) -> Result<Self, Error> {
        if N == 0 || stages == 0 || sweeps == 0 {
            return Err(Error::InvalidParameter);
        }

        check_temperatures(&schedule, stages)?;
        let mut energies = [<F as Real>::ZERO; N];

        for (energy, replica) in energies.iter_mut().zip(replicas) {
            *energy = meter::checked_energy(replica)?;
        }

        let lowest = lowest(&energies);
        best.record(&replicas[lowest]);

        Ok(Self {
            schedule,
            stages,
            sweeps,
            storages,
            best,
            state: PopulationState {
                stage: 0,
                steps: 0,
                accepted: 0,
                energies,
                best_energy: energies[lowest],
                ln_partition_ratio: <F as Real>::ZERO,
                survivors: N,
            },
            phase: Phase::Equilibrate {
                replica: 0,
                done: 0,
            },
            pending: None,
        })
    }

    /// Returns the counters and energies.
    #[must_use]
    pub const fn state(&self) -> &PopulationState<F, N> {
        &self.state
    }

    /// Returns the best-state tracker.
    #[must_use]
    pub const fn best(&self) -> &B {
        &self.best
    }

    /// Returns the temperature of the current stage.
    #[must_use]
    pub fn temperature(&self) -> F {
        self.schedule.temperature(u64::from(self.state.stage))
    }

    /// Returns `true` once the last stage is equilibrated.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self.phase, Phase::Resample) && self.state.stage + 1 >= self.stages
    }

    /// Processes proposals and resampling steps until the budget or the run ends.
    ///
    /// A proposal costs one step, one evaluation and its work units; a resampling step
    /// costs `N` work units for the copies and nothing else. The budget rule is that of
    /// [`Annealer::advance`](crate::Annealer::advance).
    ///
    /// # Errors
    ///
    /// - [`Error::NonFiniteEnergy`] if a move's energy change is NaN; its trial is rolled
    ///   back and it is not counted.
    /// - What the Metropolis-Hastings test reports for bad proposal probabilities.
    pub fn advance<Q, R>(
        &mut self,
        replicas: &mut [P; N],
        proposal: &mut Q,
        rng: &mut R,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        let mut spent = Work::ZERO;

        let stop = loop {
            if self.is_complete() {
                break StopReason::Completed;
            }

            let cost = match self.phase {
                Phase::Resample => self.resample(replicas, rng, budget),
                Phase::Equilibrate { replica, .. } => {
                    self.equilibrate(&mut replicas[replica], proposal, rng, budget)?
                }
            };

            let Some(cost) = cost else {
                break StopReason::BudgetExhausted;
            };

            budget.charge(cost)?;
            spent = spent.saturating_add(cost);
        };

        Ok(Progress::new(spent, stop))
    }

    /// Makes one Metropolis-Hastings proposal on `replica` at the stage temperature.
    ///
    /// Returns its cost, or `None` if it did not fit into `budget`.
    fn equilibrate<Q, R>(
        &mut self,
        replica: &mut P,
        proposal: &mut Q,
        rng: &mut R,
        budget: &Budget,
    ) -> Result<Option<Work>, Error>
    where
        Q: HastingsProposal<P>,
        R: Rng + ?Sized,
    {
        if !budget.can_afford(CHEAPEST) {
            return Ok(None);
        }

        let temperature = self.temperature();
        let proposed = match self.pending.take() {
            Some(proposed) => proposed,
            None => proposal.propose_at(replica, temperature, rng),
        };

        let Some(begun) = meter::begin(replica, &proposed.mv, budget)? else {
            self.pending = Some(proposed);
            return Ok(None);
        };

        let delta = begun.evaluation.delta;
        let decided = F::accept(
            delta,
            temperature,
            proposed.log_q_forward,
            proposed.log_q_reverse,
            rng,
        );
        let accepted = match decided {
            Ok(accepted) => accepted,
            Err(error) => {
                replica.rollback(begun.trial);
                return Err(error);
            }
        };

        if accepted {
            replica.commit(&proposed.mv, begun.trial, delta);
            self.moved(replica, delta);
        } else {
            replica.rollback(begun.trial);
        }

        self.state.steps += 1;
        self.next_proposal();

        Ok(Some(begun.cost))
    }

    /// Updates the energy of the current replica after a committed move.
    fn moved(&mut self, replica: &P, delta: F) {
        let Phase::Equilibrate { replica: index, .. } = self.phase else {
            return;
        };

        let energy = self.state.energies[index].add_delta(delta);
        self.state.energies[index] = energy;
        self.state.accepted += 1;

        if energy < self.state.best_energy {
            self.state.best_energy = energy;
            self.best.record(replica);
        }
    }

    /// Advances the equilibration counters past one proposal.
    const fn next_proposal(&mut self) {
        let Phase::Equilibrate { replica, done } = self.phase else {
            return;
        };

        self.phase = if done + 1 < self.sweeps {
            Phase::Equilibrate {
                replica,
                done: done + 1,
            }
        } else if replica + 1 < N {
            Phase::Equilibrate {
                replica: replica + 1,
                done: 0,
            }
        } else {
            Phase::Resample
        };
    }

    /// Resamples the population into the next stage.
    ///
    /// Returns its cost, or `None` if it did not fit into `budget`.
    fn resample<R: Rng + ?Sized>(
        &mut self,
        replicas: &mut [P; N],
        rng: &mut R,
        budget: &Budget,
    ) -> Option<Work> {
        let cost = Work::new(0, 0, N as u64);

        if !budget.can_afford(cost) {
            return None;
        }

        let current = self.temperature();
        let next = self.schedule.temperature(u64::from(self.state.stage) + 1);
        let weights = Weights::new(&self.state.energies, F::ONE / next - F::ONE / current);
        let ancestors = weights.systematic(F::unit(rng));

        self.copy_ancestors(replicas, &ancestors);
        self.state.ln_partition_ratio = self.state.ln_partition_ratio + weights.ln_mean;
        self.state.survivors = distinct(&ancestors);
        self.state.stage += 1;
        self.phase = Phase::Equilibrate {
            replica: 0,
            done: 0,
        };

        Some(cost)
    }

    /// Replaces every replica by a copy of its ancestor, energies included.
    fn copy_ancestors(&mut self, replicas: &mut [P; N], ancestors: &[usize; N]) {
        for (replica, storage) in replicas.iter().zip(&mut self.storages) {
            replica.snapshot_into(storage.borrow_mut());
        }

        let energies = self.state.energies;

        for (index, replica) in replicas.iter_mut().enumerate() {
            let ancestor = ancestors[index];
            replica.restore_from(self.storages[ancestor].borrow());
            self.state.energies[index] = energies[ancestor];
        }
    }
}

/// Normalized Boltzmann weights of a resampling step.
struct Weights<F, const N: usize> {
    /// `exp(−Δβ (Eᵢ − E_min))` per replica; at least one of them is one.
    relative: [F; N],
    /// Sum of `relative`.
    total: F,
    /// `ln(mean of exp(−Δβ Eᵢ))`, the free-energy increment of the step.
    ln_mean: F,
}

impl<F: Float, const N: usize> Weights<F, N> {
    /// Computes the weights of `energies` for an inverse-temperature step `delta_beta`.
    ///
    /// The weights are taken relative to the lowest energy, so that the exponentials
    /// neither overflow nor all underflow.
    fn new(energies: &[F; N], delta_beta: F) -> Self {
        let lowest = energies[lowest(energies)];
        let relative =
            core::array::from_fn(|index| (-delta_beta * (energies[index] - lowest)).exp());
        let total = relative
            .iter()
            .fold(<F as Real>::ZERO, |sum, &weight| sum + weight);
        let ln_mean = -delta_beta * lowest + (total / F::from_count(N as u64)).ln();

        Self {
            relative,
            total,
            ln_mean,
        }
    }

    /// Returns the ancestor of each new replica by systematic resampling at `offset` in
    /// `[0, 1)`.
    ///
    /// Replica `i` descends from the replica whose cumulative weight interval contains
    /// `(offset + i) / N` of the total. The ancestors come out in ascending order.
    fn systematic(&self, offset: F) -> [usize; N] {
        let mut ancestors = [0; N];
        let mut ancestor = 0;
        let mut cumulative = self.relative[0];
        let spacing = self.total / F::from_count(N as u64);

        for (index, slot) in ancestors.iter_mut().enumerate() {
            let target = (offset + F::from_count(index as u64)) * spacing;

            while cumulative <= target && ancestor + 1 < N {
                ancestor += 1;
                cumulative = cumulative + self.relative[ancestor];
            }

            *slot = ancestor;
        }

        ancestors
    }
}

/// Returns the index of the lowest energy, the first one on ties.
fn lowest<F: PartialOrd + Copy>(energies: &[F]) -> usize {
    (1..energies.len()).fold(0, |best, index| {
        if energies[index] < energies[best] {
            index
        } else {
            best
        }
    })
}

/// Returns the number of distinct values in an ascending array.
fn distinct<const N: usize>(ancestors: &[usize; N]) -> usize {
    1 + ancestors
        .windows(2)
        .filter(|pair| pair[0] != pair[1])
        .count()
}

/// Checks that every stage temperature is positive and finite.
fn check_temperatures<F: Float, S: Schedule<F>>(schedule: &S, stages: u32) -> Result<(), Error> {
    let valid = (0..u64::from(stages)).all(|stage| {
        let temperature = schedule.temperature(stage);

        temperature.is_finite() && temperature > <F as Real>::ZERO
    });

    if valid {
        Ok(())
    } else {
        Err(Error::InvalidTemperature)
    }
}

#[cfg(test)]
mod tests {
    use super::{Weights, distinct};

    /// Equal energies keep every replica exactly once.
    #[test]
    fn equal_weights_keep_everyone() {
        let weights = Weights::new(&[1.0_f64; 4], 0.5);
        let ancestors = weights.systematic(0.3);

        assert_eq!(ancestors, [0, 1, 2, 3]);
        assert!((weights.ln_mean - (-0.5)).abs() < 1e-12);
    }

    /// A much lower energy takes over the whole population.
    #[test]
    fn dominant_replica_takes_over() {
        let weights = Weights::new(&[10.0_f64, 0.0, 10.0, 10.0], 10.0);
        let ancestors = weights.systematic(0.5);

        assert_eq!(ancestors, [1; 4]);
        assert_eq!(distinct(&ancestors), 1);
    }

    /// Lower energies get larger weights when the next stage is colder.
    #[test]
    fn colder_stage_favours_low_energies() {
        let weights = Weights::new(&[0.0_f64, 1.0, 2.0], 0.7);

        assert!(weights.relative[0] > weights.relative[1]);
        assert!(weights.relative[1] > weights.relative[2]);
    }

    /// Every replica gets the floor or the ceiling of its expected number of copies.
    #[test]
    fn copies_round_the_expected_counts() {
        let energies = [0.3_f64, 2.0, 0.0, 1.1, 4.0, 0.9, 2.5];
        let weights = Weights::new(&energies, 0.8);

        for offset in [0.0, 0.17, 0.5, 0.93] {
            let ancestors = weights.systematic(offset);

            for (replica, &weight) in weights.relative.iter().enumerate() {
                let copies = ancestors.iter().filter(|&&a| a == replica).count();
                let copies = f64::from(u32::try_from(copies).expect("at most 7 copies"));
                let expected = weight / weights.total * 7.0;

                assert!(
                    (copies - expected).abs() < 1.0,
                    "offset {offset}, replica {replica}: {copies} copies, {expected} expected"
                );
            }
        }
    }
}
