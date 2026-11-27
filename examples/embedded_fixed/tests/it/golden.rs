//! Tests that pin the reference runs: recorded outcomes, optimality and slicing invariance.

use embedded_fixed::{
    GOLDEN_512, GOLDEN_1024, SEED, TASKS, Timetable, UniformReassign, XorShift32, anneal,
};
use temper_san::{Annealer, FixedGeometric, Symmetric};

/// Energy of a conflict-free timetable with a load of 28 in every slot; nothing can be lower.
const OPTIMUM: i32 = 4 * 28 * 28;

/// Runs [`anneal`] in fresh buffers and returns the outcome with the best timetable.
fn run(seed: u32, steps: u64) -> (embedded_fixed::Outcome, [u8; TASKS]) {
    let mut state = [0xFF; TASKS];
    let mut best = [0xFF; TASKS];
    let outcome = anneal(&mut state, &mut best, seed, steps).expect("the instance is valid");

    assert_eq!(state, best, "both buffers hold the best timetable");

    (outcome, state)
}

/// 512 proposals reproduce the recorded outcome bit for bit.
///
/// The firmware checks the 1024-proposal run against its record on the target; this and the
/// next test check the same code against the same constants on the host.
#[test]
fn run_of_512_proposals_matches_the_golden_outcome() {
    let (outcome, _) = run(SEED, 512);

    assert_eq!(outcome, GOLDEN_512, "digest {:#010x}", outcome.digest);
}

/// 1024 proposals reproduce the recorded outcome bit for bit.
#[test]
fn run_of_1024_proposals_matches_the_golden_outcome() {
    let (outcome, _) = run(SEED, 1024);

    assert_eq!(outcome, GOLDEN_1024, "digest {:#010x}", outcome.digest);
}

/// The golden run ends in the documented optimum: no conflicts, 28 units of load per slot.
#[test]
fn golden_run_reaches_the_global_optimum() {
    let (outcome, mut best) = run(SEED, 1024);
    let timetable = Timetable::from_assignment(&mut best).expect("slots are valid");

    assert_eq!(outcome.best_energy, OPTIMUM);
    assert_eq!(timetable.full_energy(), OPTIMUM);
    assert_eq!(timetable.conflicts(), 0);
    assert_eq!(timetable.loads(), &[28; 4]);
}

/// Running twice gives the same outcome, and a different seed gives a different run.
#[test]
fn outcome_is_a_function_of_the_seed() {
    assert_eq!(run(SEED, 1024), run(SEED, 1024));
    assert_ne!(run(SEED, 1024).0.digest, run(SEED + 1, 1024).0.digest);
}

/// Stepping one proposal at a time ends where the tick-sliced [`anneal`] ends.
///
/// The schedule parameters are repeated here on purpose: if they change in the library, this
/// test fails together with the golden tests.
#[test]
fn single_stepping_reaches_the_same_final_state_as_ticks() {
    let mut state = [0; TASKS];
    let mut timetable = Timetable::stacked(&mut state);
    let mut rng = XorShift32::new(SEED);
    let mut proposal = Symmetric(UniformReassign);
    let schedule = FixedGeometric::from_f64(150.0, 0.993).expect("valid schedule");
    let mut annealer = Annealer::new(schedule, &timetable).expect("finite energy");

    for _ in 0..1024 {
        annealer
            .step(&mut timetable, &mut proposal, &mut rng)
            .expect("valid step");
    }

    let tracked = annealer.state();

    assert_eq!(timetable.full_energy(), GOLDEN_1024.final_energy);
    assert_eq!(tracked.energy, GOLDEN_1024.final_energy);
    assert_eq!(tracked.best_step, GOLDEN_1024.best_step);
    assert_eq!(tracked.stats.accepted, GOLDEN_1024.accepted);
    assert_eq!(tracked.stats.uphill, GOLDEN_1024.uphill);
}
