//! Tests that asymmetric proposals are corrected by the Hastings ratio.
//!
//! The check is statistical in nature but fully deterministic: a fixed seed drives a long
//! chain at constant temperature, and the visit frequencies are compared with the Boltzmann
//! distribution the chain must converge to.

use rand_core::Rng;
use tempering::{
    Annealer, Evaluation, FromFn, HastingsProposal, Proposal, Proposed, ReversibleProblem,
};
use tempering::{Real, Symmetric};
use tempering_core::Error;

use crate::rng::SplitMix64;

/// Energies of the three levels.
const ENERGY: [f64; 3] = [0.0, 1.0, 2.0];

/// Probability with which [`Biased`] proposes each level, whatever the current one is.
const PROPOSE: [f64; 3] = [0.2, 0.3, 0.5];

/// Length of the sampled chain.
const CHAIN: u32 = 200_000;

/// A system that sits in one of three energy levels.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Levels {
    /// Index of the current level. Below 3.
    level: usize,
}

impl ReversibleProblem for Levels {
    type Move = usize;
    type Undo = usize;
    type Energy = f64;

    fn energy(&self) -> f64 {
        ENERGY[self.level]
    }

    fn evaluate(&self, target: &usize) -> Evaluation<f64> {
        Evaluation::new(ENERGY[*target] - ENERGY[self.level])
    }

    fn apply(&mut self, target: &usize, _delta: f64) -> usize {
        core::mem::replace(&mut self.level, *target)
    }

    fn undo(&mut self, previous: usize) {
        self.level = previous;
    }
}

/// Proposes levels with the fixed, non-uniform probabilities [`PROPOSE`].
///
/// The kernel is asymmetric: jumping to level 2 is more likely than jumping back.
struct Biased;

impl Biased {
    /// Draws a level index according to [`PROPOSE`].
    fn draw<R: Rng + ?Sized>(rng: &mut R) -> usize {
        match rng.next_u32() % 10 {
            0..2 => 0,
            2..5 => 1,
            _ => 2,
        }
    }
}

impl HastingsProposal<Levels> for Biased {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &Levels, rng: &mut R) -> Proposed<usize, f64> {
        let target = Self::draw(rng);

        Proposed {
            mv: target,
            log_q_forward: PROPOSE[target].ln(),
            log_q_reverse: PROPOSE[problem.level].ln(),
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
    forward: f64,
    /// Reported reverse log-probability.
    reverse: f64,
}

impl HastingsProposal<Levels> for Claims {
    fn propose<R: Rng + ?Sized>(&mut self, _: &Levels, _: &mut R) -> Proposed<usize, f64> {
        Proposed {
            mv: 2,
            log_q_forward: self.forward,
            log_q_reverse: self.reverse,
        }
    }
}

/// Runs a chain at temperature one and returns how often each level was occupied.
fn occupancy<Q: HastingsProposal<Levels>>(mut proposal: Q) -> [f64; 3] {
    let mut problem = Levels { level: 0 };
    let mut rng = SplitMix64::new(0xD1CE);
    let mut annealer = Annealer::new(FromFn(|_| 1.0_f64), &problem).unwrap();
    let mut visits = [0_u32; 3];

    for _ in 0..CHAIN {
        annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();
        visits[problem.level] += 1;
    }

    visits.map(|count| f64::from(count) / f64::from(CHAIN))
}

/// Returns the Boltzmann distribution over the levels at temperature one.
fn boltzmann() -> [f64; 3] {
    let weights = ENERGY.map(|energy| (-energy).exp());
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

/// With the Hastings correction, a biased kernel still samples the Boltzmann distribution.
#[test]
fn corrected_biased_kernel_samples_boltzmann() {
    let deviation = max_deviation(occupancy(Biased), boltzmann());

    assert!(deviation < 0.01, "deviation {deviation}");
}

/// Control: the same kernel treated as symmetric samples a visibly different distribution.
///
/// This guards the test above against passing for the wrong reason.
#[test]
fn uncorrected_biased_kernel_misses_boltzmann() {
    let deviation = max_deviation(occupancy(Symmetric(Biased)), boltzmann());

    assert!(deviation > 0.05, "deviation {deviation}");
}

/// A large enough reverse probability makes even a worsening move certain.
#[test]
fn hastings_ratio_can_force_acceptance() {
    let mut problem = Levels { level: 0 };
    let mut rng = SplitMix64::new(3);
    let mut annealer = Annealer::new(FromFn(|_| 1.0_f64), &problem).unwrap();
    let mut proposal = Claims {
        forward: -10.0,
        reverse: 0.0,
    };

    for _ in 0..50 {
        problem.level = 0;
        annealer.resync(&problem).unwrap();

        let report = annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();

        assert!(report.accepted && report.delta > 0.0);
    }
}

/// An irreversible move is never accepted, even at high temperature.
#[test]
fn irreversible_move_is_never_accepted() {
    let mut problem = Levels { level: 0 };
    let mut rng = SplitMix64::new(3);
    let mut annealer = Annealer::new(FromFn(|_| 1.0e9_f64), &problem).unwrap();
    let mut proposal = Claims {
        forward: 0.0,
        reverse: f64::NEG_INFINITY,
    };

    for _ in 0..50 {
        let report = annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();

        assert!(!report.accepted);
    }

    assert_eq!(problem.level, 0);
}

/// Contradictory proposal probabilities are reported instead of silently used.
#[test]
fn invalid_proposal_probabilities_are_reported() {
    let mut problem = Levels { level: 0 };
    let mut rng = SplitMix64::new(3);
    let mut annealer = Annealer::new(FromFn(|_| 1.0_f64), &problem).unwrap();

    for (forward, reverse) in [
        (f64::NAN, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (0.0, f64::NAN),
        (0.0, f64::INFINITY),
    ] {
        let mut proposal = Claims { forward, reverse };
        let step = annealer.step(&mut problem, &mut proposal, &mut rng);

        assert_eq!(step, Err(Error::InvalidProbability));
    }

    assert_eq!(annealer.state().step, 0);
    assert_eq!(<f64 as Real>::ZERO.to_bits(), 0.0_f64.to_bits());
}
