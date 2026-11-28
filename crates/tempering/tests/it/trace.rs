//! Tests for reproducibility: golden traces, slicing invariance and decision rules.

use proptest::prelude::{Strategy, prop_assert, prop_assert_eq, prop_oneof, proptest};
use tempering::{Annealer, FromFn, Geometric, ReversibleProblem, StepReport, Symmetric};
use tempering_core::{Budget, Error};

use crate::rng::SplitMix64;
use crate::slotting::{Slotting, TASKS, UniformReassign, seeds, slottings};

/// Seed of the golden run.
const GOLDEN_SEED: u64 = 0x5EED_CAFE;

/// Number of steps in the golden run. Fits the bits of one `u64` acceptance mask.
const GOLDEN_STEPS: u32 = 64;

/// The schedule of the golden run.
fn golden_schedule() -> Geometric<f64> {
    Geometric::new(60.0, 0.93).expect("valid schedule parameters")
}

/// Runs the golden configuration step by step and returns the acceptance mask and the end
/// state. Bit `k` of the mask is set if step `k` was accepted.
fn golden_run() -> (u64, Slotting, Annealer<Slotting, Geometric<f64>>) {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(GOLDEN_SEED);
    let mut proposal = Symmetric(UniformReassign);
    let mut annealer = Annealer::new(golden_schedule(), &problem).unwrap();
    let mut accepted_mask = 0_u64;

    for bit in 0..GOLDEN_STEPS {
        let report = annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();
        accepted_mask |= u64::from(report.accepted) << bit;
    }

    (accepted_mask, problem, annealer)
}

/// A fixed seed reproduces a recorded sequence of decisions, energies and the end state.
///
/// If this fails after an intentional change to proposal order, random number consumption
/// or the acceptance rule, record the new values and call the change out as trace-breaking.
#[test]
fn fixed_seed_reproduces_the_golden_trace() {
    let (accepted_mask, problem, annealer) = golden_run();
    let state = annealer.state();

    assert_eq!(accepted_mask, GOLDEN_MASK, "mask {accepted_mask:#018x}");
    assert_eq!(problem.assignment(), &GOLDEN_ASSIGNMENT);
    assert_eq!(
        state.energy.to_bits(),
        GOLDEN_ENERGY.to_bits(),
        "{}",
        state.energy
    );
    assert_eq!(state.best_energy.to_bits(), GOLDEN_BEST_ENERGY.to_bits());
    assert_eq!(state.best_step, GOLDEN_BEST_STEP);
    assert_eq!(state.stats.accepted, u64::from(GOLDEN_MASK.count_ones()));
    assert_eq!(state.stats.uphill, GOLDEN_UPHILL);
}

/// Acceptance decisions of the golden run; bit `k` belongs to step `k`.
const GOLDEN_MASK: u64 = 0x9DE3_A839_9DCD_BFBF;

/// Assignment after the golden run.
const GOLDEN_ASSIGNMENT: [u8; TASKS] = [0, 3, 2, 3, 0, 0, 1, 2, 3, 1, 0, 2];

/// Current energy after the golden run.
const GOLDEN_ENERGY: f64 = 277.0;

/// Best energy seen during the golden run.
const GOLDEN_BEST_ENERGY: f64 = 277.0;

/// Step count right after the best energy was reached.
const GOLDEN_BEST_STEP: u64 = 54;

/// Number of accepted uphill moves in the golden run.
const GOLDEN_UPHILL: u64 = 3;

/// Returns a strategy for one budget slice of any kind, small enough to force many slices.
fn slices() -> impl Strategy<Value = Budget> {
    prop_oneof![
        (0_u32..9).prop_map(Budget::Steps),
        (0_u32..9).prop_map(Budget::Evaluations),
        (0_u64..12).prop_map(Budget::WorkUnits),
    ]
}

/// A schedule that is hot for a while and then exactly zero.
fn quench(step: u64) -> f64 {
    if step < 40 { 80.0 } else { 0.0 }
}

proptest! {
    /// Slicing a run into arbitrary budgets of mixed kinds does not change its path.
    #[test]
    fn slicing_does_not_change_the_path(
        problem in slottings(),
        seed in seeds(),
        budgets in proptest::collection::vec(slices(), 0..40),
    ) {
        let mut sliced_problem = problem.clone();
        let mut sliced_rng = SplitMix64::new(seed);
        let mut sliced = Annealer::new(golden_schedule(), &sliced_problem).unwrap();

        for mut budget in budgets {
            sliced
                .advance(
                    &mut sliced_problem,
                    &mut Symmetric(UniformReassign),
                    &mut sliced_rng,
                    &mut budget,
                )
                .unwrap();
        }

        let mut whole_problem = problem;
        let mut whole_rng = SplitMix64::new(seed);
        let mut whole = Annealer::new(golden_schedule(), &whole_problem).unwrap();

        for _ in 0..sliced.state().step {
            whole
                .step(&mut whole_problem, &mut Symmetric(UniformReassign), &mut whole_rng)
                .unwrap();
        }

        prop_assert_eq!(&sliced_problem, &whole_problem);
        prop_assert_eq!(sliced.state(), whole.state());
    }

    /// Reports are consistent, non-worsening moves are always accepted, and at zero
    /// temperature worsening moves never are.
    #[test]
    fn decisions_follow_the_metropolis_rule(mut problem in slottings(), seed in seeds()) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(FromFn(quench), &problem).unwrap();
        let mut energy = problem.energy();

        for index in 0..120_u64 {
            let report: StepReport<f64> = annealer
                .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
                .unwrap();

            if report.accepted {
                energy += report.delta;
            }

            prop_assert_eq!(report.step, index);
            prop_assert_eq!(report.temperature.to_bits(), quench(index).to_bits());
            prop_assert_eq!(report.energy.to_bits(), energy.to_bits());
            prop_assert_eq!(problem.energy().to_bits(), energy.to_bits());
            prop_assert!(report.accepted || report.delta > 0.0);
            prop_assert!(report.temperature > 0.0 || !report.accepted || report.delta <= 0.0);
        }
    }
}

/// An invalid temperature is reported, and the failing step leaves no trace.
#[test]
fn invalid_temperature_fails_without_side_effects() {
    let mut problem = Slotting::stacked();
    let untouched = problem.clone();
    let mut rng = SplitMix64::new(1);
    let mut annealer = Annealer::new(FromFn(|_| f64::NAN), &problem).unwrap();
    let mut budget = Budget::Steps(5);

    let step = annealer.step(&mut problem, &mut Symmetric(UniformReassign), &mut rng);
    let advance = annealer.advance(
        &mut problem,
        &mut Symmetric(UniformReassign),
        &mut rng,
        &mut budget,
    );

    assert_eq!(step, Err(Error::InvalidTemperature));
    assert_eq!(advance, Err(Error::InvalidTemperature));
    assert_eq!(problem, untouched);
    assert_eq!(annealer.state().step, 0);
    assert_eq!(budget, Budget::Steps(5));
}

/// A negative temperature is rejected just like NaN.
#[test]
fn negative_temperature_is_rejected() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(1);
    let mut annealer = Annealer::new(FromFn(|_| -1.0_f64), &problem).unwrap();

    let step = annealer.step(&mut problem, &mut Symmetric(UniformReassign), &mut rng);

    assert_eq!(step, Err(Error::InvalidTemperature));
}

/// Annealing the worst-case fixture finds a markedly better distribution.
#[test]
fn annealing_improves_the_stacked_fixture() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(2024);
    let schedule = Geometric::new(200.0, 0.995).unwrap();
    let mut annealer = Annealer::with_checkpoint(schedule, &problem, [0; TASKS]).unwrap();
    let initial = annealer.state().energy;

    annealer
        .advance(
            &mut problem,
            &mut Symmetric(UniformReassign),
            &mut rng,
            &mut Budget::Steps(4_000),
        )
        .unwrap();

    // 33 weight units over four slots: the optimum is 9 + 8 + 8 + 8, energy 273.
    assert_eq!(initial.to_bits(), 1089.0_f64.to_bits());
    assert_eq!(annealer.state().best_energy.to_bits(), 273.0_f64.to_bits());
}

/// A schedule failure in the middle of a slice keeps earlier work, draws nothing and leaves
/// the run resumable on its original path.
#[test]
fn mid_slice_temperature_failure_is_recoverable() {
    /// Step index at which the broken schedule returns NaN.
    const BAD_STEP: u64 = 7;
    let broken = FromFn(|step| if step == BAD_STEP { f64::NAN } else { 30.0 });
    let healthy = FromFn(|_| 30.0_f64);

    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(11);
    let mut annealer = Annealer::new(broken, &problem).unwrap();
    let mut budget = Budget::Steps(20);
    let failure = annealer.advance(
        &mut problem,
        &mut Symmetric(UniformReassign),
        &mut rng,
        &mut budget,
    );

    let mut reference_problem = Slotting::stacked();
    let mut reference_rng = SplitMix64::new(11);
    let mut reference = Annealer::new(healthy, &reference_problem).unwrap();
    reference
        .advance(
            &mut reference_problem,
            &mut Symmetric(UniformReassign),
            &mut reference_rng,
            &mut Budget::Steps(u32::try_from(BAD_STEP).unwrap()),
        )
        .unwrap();

    assert_eq!(failure, Err(Error::InvalidTemperature));
    assert_eq!(annealer.state().step, BAD_STEP);
    assert_eq!(budget.remaining(), 20 - BAD_STEP);
    assert_eq!(problem, reference_problem);
    assert_eq!(annealer.state(), reference.state());
    assert_eq!(rng, reference_rng, "the failing step must not draw");
}
