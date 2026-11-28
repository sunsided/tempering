//! Tests that a proposal is told the temperature its move will be decided at.

use rand_core::Rng;
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{
    Annealer, Evaluation, Geometric, Proposal, ReversibleProblem, Schedule, Symmetric,
};
use tempering_core::Budget;

/// Number of proposals in the test runs.
const STEPS: u32 = 400;

/// A position on a line; the energy is the squared distance from the origin.
#[derive(Debug, Clone, PartialEq)]
struct Walker {
    /// The current position.
    position: f64,
}

impl ReversibleProblem for Walker {
    type Move = f64;
    type Undo = f64;
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.position * self.position
    }

    fn evaluate(&self, offset: &f64) -> Evaluation<f64> {
        let moved = self.position + offset;

        Evaluation::with_work(moved * moved - self.energy(), 5)
    }

    fn apply(&mut self, offset: &f64, _delta: f64) -> f64 {
        let moved = self.position + offset;

        core::mem::replace(&mut self.position, moved)
    }

    fn undo(&mut self, previous: f64) {
        self.position = previous;
    }
}

/// Steps by a uniform offset whose width is the square root of the temperature, and records
/// every temperature it was told.
#[derive(Debug, Default)]
struct Stride {
    /// Bit patterns of the temperatures seen, one per proposal drawn, folded into a digest.
    digest: u64,
    /// Number of proposals drawn.
    drawn: u32,
    /// Largest temperature seen in the most recent call.
    last: f64,
}

impl Proposal<Walker> for Stride {
    fn propose<R: Rng + ?Sized>(&mut self, _walker: &Walker, _rng: &mut R) -> f64 {
        unreachable!("the annealer calls propose_at")
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        _walker: &Walker,
        temperature: f64,
        rng: &mut R,
    ) -> f64 {
        self.digest = self.digest.rotate_left(7) ^ temperature.to_bits();
        self.drawn += 1;
        self.last = temperature;

        let unit = f64::from(rng.next_u32()) / f64::from(u32::MAX) - 0.5;

        unit * temperature.sqrt()
    }
}

/// Returns the schedule of the test runs.
fn schedule() -> Geometric<f64> {
    Geometric::between(100.0, 0.01, u64::from(STEPS)).unwrap()
}

/// Every proposal sees exactly the temperature of its step.
#[test]
fn proposal_sees_the_temperature_of_its_step() {
    let mut walker = Walker { position: 40.0 };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut proposal = Symmetric(Stride::default());
    let mut annealer = Annealer::new(schedule(), &walker).unwrap();
    let mut expected = 0_u64;

    for step in 0..u64::from(STEPS) {
        expected = expected.rotate_left(7) ^ schedule().temperature(step).to_bits();

        let report = annealer.step(&mut walker, &mut proposal, &mut rng).unwrap();

        assert_eq!(report.temperature.to_bits(), proposal.0.last.to_bits());
    }

    assert_eq!(proposal.0.digest, expected);
    assert_eq!(proposal.0.drawn, STEPS);
    assert!(walker.position.abs() < 1.0, "ended at {}", walker.position);
}

/// A proposal kept across a budget boundary is not drawn again, so slicing changes neither
/// the temperatures seen nor the path.
#[test]
fn slicing_does_not_change_what_the_proposal_sees() {
    let mut whole = Walker { position: 40.0 };
    let mut sliced = whole.clone();
    let mut whole_proposal = Symmetric(Stride::default());
    let mut sliced_proposal = Symmetric(Stride::default());
    let mut whole_rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut sliced_rng = whole_rng.clone();

    let mut reference = Annealer::new(schedule(), &whole)
        .unwrap()
        .with_step_limit(u64::from(STEPS));
    reference
        .advance(
            &mut whole,
            &mut whole_proposal,
            &mut whole_rng,
            &mut Budget::Steps(STEPS),
        )
        .unwrap();

    let mut annealer = Annealer::new(schedule(), &sliced)
        .unwrap()
        .with_step_limit(u64::from(STEPS));

    while !annealer.is_complete() {
        // Seven work units: one proposal fits, the second is begun and kept.
        annealer
            .advance(
                &mut sliced,
                &mut sliced_proposal,
                &mut sliced_rng,
                &mut Budget::WorkUnits(7),
            )
            .unwrap();
    }

    assert_eq!(sliced_proposal.0.digest, whole_proposal.0.digest);
    assert_eq!(sliced_proposal.0.drawn, STEPS);
    assert_eq!(sliced.position.to_bits(), whole.position.to_bits());
    assert_eq!(sliced_rng, whole_rng);
}
