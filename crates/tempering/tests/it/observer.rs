//! Tests for observers: they see every decided proposal and do not change the run.

use tempering::{Annealer, Geometric, Recorder, StepReport, Symmetric};
use tempering_core::Budget;

use crate::rng::SplitMix64;
use crate::slotting::{Slotting, UniformReassign};

/// Number of proposals in the observed runs.
const STEPS: u32 = 200;

/// The schedule of the observed runs.
fn schedule() -> Geometric<f64> {
    Geometric::new(60.0, 0.97).expect("valid schedule parameters")
}

/// A report with every field cleared, to initialize recorder storage.
const BLANK: StepReport<f64> = StepReport {
    step: 0,
    temperature: 0.0,
    delta: 0.0,
    accepted: false,
    new_best: false,
    energy: 0.0,
    work_units: 0,
};

/// A recorder captures exactly the reports that stepping one by one returns.
#[test]
fn recorder_captures_the_reports_of_step() {
    let mut stepped = Slotting::stacked();
    let mut stepped_rng = SplitMix64::new(21);
    let mut reference = Annealer::new(schedule(), &stepped).unwrap();
    let expected: [StepReport<f64>; STEPS as usize] = core::array::from_fn(|_| {
        reference
            .step(
                &mut stepped,
                &mut Symmetric(UniformReassign),
                &mut stepped_rng,
            )
            .unwrap()
    });

    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(21);
    let mut annealer = Annealer::new(schedule(), &problem)
        .unwrap()
        .with_step_limit(u64::from(STEPS));
    let mut storage = [BLANK; STEPS as usize];
    let mut recorder = Recorder::new(&mut storage);

    // Two calls with a work budget, so that a proposal is kept across the boundary.
    for budget in [Budget::WorkUnits(101), Budget::Steps(STEPS)] {
        let mut budget = budget;
        annealer
            .advance_with(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut budget,
                &mut recorder,
            )
            .unwrap();
    }

    assert!(recorder.is_full());
    assert_eq!(recorder.reports(), &expected[..]);
    assert_eq!(recorder.dropped(), 0);
}

/// A closure sees every proposal, and the flags it sees add up to the counters.
#[test]
fn closure_sees_every_decision() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(21);
    let mut annealer = Annealer::new(schedule(), &problem).unwrap();
    let mut seen = 0_u64;
    let mut accepted = 0_u64;
    let mut new_bests = 0_u64;
    let mut next_step = 0_u64;

    annealer
        .advance_with(
            &mut problem,
            &mut Symmetric(UniformReassign),
            &mut rng,
            &mut Budget::Steps(STEPS),
            &mut |report: &StepReport<f64>| {
                assert_eq!(report.step, next_step);
                assert!(report.accepted || !report.new_best);
                next_step += 1;
                seen += 1;
                accepted += u64::from(report.accepted);
                new_bests += u64::from(report.new_best);
            },
        )
        .unwrap();

    assert_eq!(seen, u64::from(STEPS));
    assert_eq!(accepted, annealer.state().stats.accepted);
    assert_eq!(new_bests, annealer.state().stats.new_bests);
    assert!(new_bests > 0);
}

/// Observing a run changes neither its path nor its random number consumption.
#[test]
fn observing_does_not_change_the_run() {
    let mut plain = Slotting::stacked();
    let mut plain_rng = SplitMix64::new(8);
    let mut plain_annealer = Annealer::new(schedule(), &plain).unwrap();
    plain_annealer
        .advance(
            &mut plain,
            &mut Symmetric(UniformReassign),
            &mut plain_rng,
            &mut Budget::Steps(STEPS),
        )
        .unwrap();

    let mut observed = Slotting::stacked();
    let mut observed_rng = SplitMix64::new(8);
    let mut observed_annealer = Annealer::new(schedule(), &observed).unwrap();
    let mut storage = [BLANK; 4];
    let mut recorder = Recorder::new(&mut storage);
    observed_annealer
        .advance_with(
            &mut observed,
            &mut Symmetric(UniformReassign),
            &mut observed_rng,
            &mut Budget::Steps(STEPS),
            &mut recorder,
        )
        .unwrap();

    assert_eq!(observed, plain);
    assert_eq!(observed_annealer.state(), plain_annealer.state());
    assert_eq!(observed_rng, plain_rng);

    // The small recorder kept the first four reports and counted the rest.
    assert_eq!(recorder.reports().len(), 4);
    assert_eq!(recorder.dropped(), u64::from(STEPS) - 4);

    recorder.clear();
    assert_eq!(recorder.reports().len(), 0);
    assert_eq!(recorder.dropped(), 0);
}
