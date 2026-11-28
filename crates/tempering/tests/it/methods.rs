//! Tests for the local-search methods that share the annealer's state machine: threshold
//! accepting, hill climbing and annealing under adaptive cooling.

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use rand_core::Rng;
use tempering::{
    Annealer, Descent, Geometric, HillClimber, LamSwartz, ReversibleProblem, Schedule,
    StrictDescent, Symmetric, Threshold, ThresholdAccepting,
};
use tempering_core::{Budget, StopReason};

use crate::rng::SplitMix64;
use crate::slotting::{Slotting, UniformReassign, seeds, slottings};

/// The lowest energy the stacked fixture can reach: loads of 8, 8, 8 and 9.
const LEVEL_LOAD_ENERGY: f64 = 273.0;

/// Returns `rng` advanced by `words` 32-bit draws.
fn advanced(mut rng: SplitMix64, words: u64) -> SplitMix64 {
    for _ in 0..words {
        let _ = rng.next_u32();
    }

    rng
}

/// Threshold accepting levels the stacked fixture and never draws for a decision.
#[test]
fn threshold_accepting_levels_the_load_without_randomness() {
    /// Number of proposals in the run.
    const STEPS: u32 = 4_000;
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(0x7A);
    let schedule = Geometric::between(60.0, 0.5, u64::from(STEPS)).unwrap();
    let mut run: ThresholdAccepting<Slotting, _> =
        Annealer::threshold_accepting(schedule, &problem).unwrap();

    let progress = run
        .advance(
            &mut problem,
            &mut Symmetric(UniformReassign),
            &mut rng,
            &mut Budget::Steps(STEPS),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::BudgetExhausted);
    assert_eq!(
        run.state().best_energy.to_bits(),
        LEVEL_LOAD_ENERGY.to_bits()
    );
    assert!(
        run.state().stats.uphill > 0,
        "the threshold admitted no worsening"
    );

    // The proposal draws two words per step; the rule draws none.
    assert_eq!(rng, advanced(SplitMix64::new(0x7A), 2 * u64::from(STEPS)));
}

/// A hill climber never moves uphill and settles in a state it cannot improve.
#[test]
fn hill_climbing_descends_to_a_local_minimum() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(0xC11B);
    let mut climber: HillClimber<Slotting> = Annealer::hill_climbing(&problem).unwrap();
    let mut previous = climber.state().energy;

    for _ in 0..3_000 {
        let report = climber
            .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
            .unwrap();

        assert!(report.energy <= previous);
        assert_eq!(report.accepted, report.delta <= 0.0);
        previous = report.energy;
    }

    assert_eq!(climber.state().stats.uphill, 0);
    assert!(climber.state().steps_since_best() > 1_000);
    assert_eq!(
        climber.state().energy.to_bits(),
        ReversibleProblem::energy(&problem).to_bits()
    );
    assert!(
        climber.state().energy <= 281.0,
        "{}",
        climber.state().energy
    );
}

/// Strict descent keeps the state unless the energy falls, so every acceptance is a new
/// best.
#[test]
fn strict_descent_accepts_improvements_only() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(0xC11B);
    let mut climber = Annealer::hill_climbing(&problem)
        .unwrap()
        .with_acceptance(StrictDescent);

    for _ in 0..1_000 {
        let report = climber
            .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
            .unwrap();

        assert_eq!(report.accepted, report.delta < 0.0);
        assert_eq!(report.accepted, report.new_best);
    }

    assert_eq!(
        climber.state().stats.accepted,
        climber.state().stats.new_bests
    );
}

/// The acceptance rule can be replaced mid-run without losing progress.
#[test]
fn switching_the_rule_keeps_the_progress() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(5);
    let mut proposal = Symmetric(UniformReassign);
    let schedule = Geometric::new(60.0_f64, 0.99).unwrap();
    let mut annealer = Annealer::new(schedule, &problem)
        .unwrap()
        .with_step_limit(600);

    annealer
        .advance(
            &mut problem,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(300),
        )
        .unwrap();
    let midway = *annealer.state();

    let mut finisher = annealer.with_acceptance(Descent);
    assert_eq!(*finisher.state(), midway);

    let progress = finisher
        .advance(
            &mut problem,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(1_000),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::Completed);
    assert_eq!(finisher.state().step, 600);
    assert_eq!(finisher.state().stats.uphill, midway.stats.uphill);
    assert_eq!(*finisher.acceptance(), Descent);
}

/// Runs the stacked fixture under adaptive cooling in slices of `slice` proposals.
fn adaptive_run(slice: u32) -> (Slotting, Annealer<Slotting, LamSwartz<f64>>, SplitMix64) {
    /// Number of proposals in the run.
    const STEPS: u64 = 6_000;
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(0xADA9);
    let schedule = LamSwartz::with_response(1.0, STEPS, 100, 50).unwrap();
    let mut annealer = Annealer::new(schedule, &problem)
        .unwrap()
        .with_step_limit(STEPS);

    while !annealer.is_complete() {
        annealer
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut Budget::Steps(slice),
            )
            .unwrap();
    }

    (problem, annealer, rng)
}

/// Adaptive cooling finds the level load from a poor initial temperature and ends cold.
#[test]
fn adaptive_cooling_tunes_itself() {
    let (_, annealer, _) = adaptive_run(6_000);

    assert_eq!(
        annealer.state().best_energy.to_bits(),
        LEVEL_LOAD_ENERGY.to_bits()
    );
    assert!(annealer.state().stats.uphill > 100);
    assert!(annealer.schedule().acceptance_rate() < 0.3);
}

/// The adaptive schedule depends on the decisions only, so slicing changes nothing.
#[test]
fn adaptive_cooling_is_independent_of_slicing() {
    let (whole_problem, whole, whole_rng) = adaptive_run(6_000);
    let (sliced_problem, sliced, sliced_rng) = adaptive_run(7);

    assert_eq!(sliced_problem, whole_problem);
    assert_eq!(sliced.state(), whole.state());
    assert_eq!(sliced.schedule(), whole.schedule());
    assert_eq!(sliced_rng, whole_rng);
}

proptest! {
    /// Threshold accepting decides by the inclusive comparison with the schedule value.
    #[test]
    fn threshold_decisions_follow_the_comparison(problem in slottings(), seed in seeds()) {
        let mut problem = problem;
        let mut rng = SplitMix64::new(seed);
        let schedule = Geometric::new(30.0_f64, 0.9).unwrap();
        let mut run = Annealer::new(schedule, &problem).unwrap().with_acceptance(Threshold);

        for step in 0..60 {
            let report = run
                .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
                .unwrap();

            prop_assert_eq!(report.temperature.to_bits(), schedule.temperature(step).to_bits());
            prop_assert_eq!(report.accepted, report.delta <= report.temperature);
        }

        prop_assert_eq!(
            run.state().energy.to_bits(),
            ReversibleProblem::energy(&problem).to_bits()
        );
    }

    /// A hill climber's energy never rises, from any start.
    #[test]
    fn hill_climbing_is_monotone(problem in slottings(), seed in seeds()) {
        let mut problem = problem;
        let mut rng = SplitMix64::new(seed);
        let mut climber = Annealer::hill_climbing(&problem).unwrap();
        let start = climber.state().energy;

        climber
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut Budget::Steps(200),
            )
            .unwrap();

        prop_assert!(climber.state().energy <= start);
        prop_assert_eq!(climber.state().energy.to_bits(), climber.state().best_energy.to_bits());
    }
}
