//! Tests that asymmetric proposals are corrected for integer energies, without floating
//! point in the acceptance path.
//!
//! The setup mirrors the floating-point Hastings tests: a three-level system, a biased
//! kernel, and a long deterministic chain whose visit frequencies must match the Boltzmann
//! distribution.

use core::num::NonZeroU32;

use rand_core::Rng;
use tempering::rng::Xoshiro128PlusPlus;
use tempering::{
    Annealer, Evaluation, FixedLogProbability, FixedTemperature, FromFn, HastingsProposal,
    Proposal, Proposed, ReversibleProblem, Symmetric,
};
use tempering_core::Error;

/// Energies of the three levels, in integer units.
const ENERGY: [i32; 3] = [0, 2, 4];

/// Out of ten draws, how many propose each level, whatever the current one is.
const WEIGHT: [u32; 3] = [2, 3, 5];

/// The constant temperature of the chain, in the unit of [`ENERGY`].
const TEMPERATURE: FixedTemperature = FixedTemperature::from_integer(2);

/// Length of the sampled chain.
const CHAIN: u32 = 200_000;

/// A system that sits in one of three integer energy levels.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Levels {
    /// Index of the current level. Below 3.
    level: usize,
}

impl ReversibleProblem for Levels {
    type Move = usize;
    type Undo = usize;
    type Energy = i32;

    fn energy(&self) -> i32 {
        ENERGY[self.level]
    }

    fn evaluate(&self, target: &usize) -> Evaluation<i32> {
        Evaluation::new(ENERGY[*target] - ENERGY[self.level])
    }

    fn apply(&mut self, target: &usize, _delta: i32) -> usize {
        core::mem::replace(&mut self.level, *target)
    }

    fn undo(&mut self, previous: usize) {
        self.level = previous;
    }
}

/// Proposes levels with the fixed, non-uniform weights [`WEIGHT`].
struct Biased;

impl Biased {
    /// Draws a level index according to [`WEIGHT`].
    fn draw<R: Rng + ?Sized>(rng: &mut R) -> usize {
        match rng.next_u32() % 10 {
            0..2 => 0,
            2..5 => 1,
            _ => 2,
        }
    }

    /// Returns the log-probability of proposing `level`, from integer operations only.
    fn log_probability(level: usize) -> FixedLogProbability {
        FixedLogProbability::from_ratio(WEIGHT[level], NonZeroU32::new(10).expect("not zero"))
    }
}

impl HastingsProposal<Levels> for Biased {
    fn propose<R: Rng + ?Sized>(
        &mut self,
        problem: &Levels,
        rng: &mut R,
    ) -> Proposed<usize, FixedLogProbability> {
        let target = Self::draw(rng);

        Proposed {
            mv: target,
            log_q_forward: Self::log_probability(target),
            log_q_reverse: Self::log_probability(problem.level),
        }
    }
}

impl Proposal<Levels> for Biased {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Levels, rng: &mut R) -> usize {
        Self::draw(rng)
    }
}

/// A proposal that reports a fixed pair of log-probabilities for a jump to level 2.
struct Claims {
    /// Reported forward log-probability.
    forward: FixedLogProbability,
    /// Reported reverse log-probability.
    reverse: FixedLogProbability,
}

impl HastingsProposal<Levels> for Claims {
    fn propose<R: Rng + ?Sized>(
        &mut self,
        _: &Levels,
        _: &mut R,
    ) -> Proposed<usize, FixedLogProbability> {
        Proposed {
            mv: 2,
            log_q_forward: self.forward,
            log_q_reverse: self.reverse,
        }
    }
}

/// Runs a chain at [`TEMPERATURE`] and returns how often each level was occupied.
fn occupancy<Q: HastingsProposal<Levels>>(mut proposal: Q) -> [f64; 3] {
    let mut problem = Levels { level: 0 };
    let mut rng = Xoshiro128PlusPlus::seed_from_u64(0xD1CE);
    let mut annealer = Annealer::new(FromFn(|_| TEMPERATURE), &problem).unwrap();
    let mut visits = [0_u32; 3];

    for _ in 0..CHAIN {
        annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();
        visits[problem.level] += 1;
    }

    visits.map(|count| f64::from(count) / f64::from(CHAIN))
}

/// Returns the Boltzmann distribution over the levels at [`TEMPERATURE`].
fn boltzmann() -> [f64; 3] {
    let weights = ENERGY.map(|energy| (-f64::from(energy) / 2.0).exp());
    let total: f64 = weights.iter().sum();

    weights.map(|weight| weight / total)
}

/// Returns the largest absolute difference between two distributions.
fn max_deviation(left: [f64; 3], right: [f64; 3]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// With the integer Hastings correction, a biased kernel samples the Boltzmann distribution.
#[test]
fn corrected_biased_kernel_samples_boltzmann() {
    let deviation = max_deviation(occupancy(Biased), boltzmann());

    assert!(deviation < 0.01, "deviation {deviation}");
}

/// Control: the same kernel treated as symmetric samples a visibly different distribution.
#[test]
fn uncorrected_biased_kernel_misses_boltzmann() {
    let deviation = max_deviation(occupancy(Symmetric(Biased)), boltzmann());

    assert!(deviation > 0.05, "deviation {deviation}");
}

/// An irreversible move is never accepted, even at a very high temperature.
#[test]
fn irreversible_move_is_never_accepted() {
    let mut problem = Levels { level: 0 };
    let mut rng = Xoshiro128PlusPlus::seed_from_u64(3);
    let hot = FixedTemperature::from_integer(1_000_000);
    let mut annealer = Annealer::new(FromFn(|_| hot), &problem).unwrap();
    let mut proposal = Claims {
        forward: FixedLogProbability::ZERO,
        reverse: FixedLogProbability::NEVER,
    };

    for _ in 0..50 {
        let report = annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();

        assert!(!report.accepted);
    }

    assert_eq!(problem.level, 0);
}

/// A forward probability of zero is reported, and the step does not count.
#[test]
fn impossible_forward_probability_is_reported() {
    let mut problem = Levels { level: 0 };
    let mut rng = Xoshiro128PlusPlus::seed_from_u64(3);
    let mut annealer = Annealer::new(FromFn(|_| TEMPERATURE), &problem).unwrap();
    let mut proposal = Claims {
        forward: FixedLogProbability::NEVER,
        reverse: FixedLogProbability::ZERO,
    };

    let step = annealer.step(&mut problem, &mut proposal, &mut rng);

    assert_eq!(step, Err(Error::InvalidProbability));
    assert_eq!(annealer.state().step, 0);
    assert_eq!(problem.level, 0);
}
