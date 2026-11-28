//! Budgets: a limit of `n` runs exactly `n` flip proposals, runs in slices resume to the
//! same result as one run, and both budget families stop a run.

use planning_qubo::{Qubo, Sampler, Status, Unlimited};
use tempering::qubo::{Annealing, SampleError, Settings, Tempering};
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{Budget, Work};

use crate::support::{REPLICAS, annealer, assignment_model, ground_energy, real_model, temperer};

/// The number of variables of `qubo` as a counter value.
fn variables<T: planning_qubo::Coefficient>(qubo: &Qubo<T>) -> u64 {
    u64::try_from(qubo.num_variables()).expect("few variables")
}

/// Runs `sampler` on `qubo` in slices of `slice` proposals and returns the final sample.
fn sliced<S>(sampler: &mut S, qubo: &Qubo<i64>, slice: u32) -> (Vec<bool>, i64, u64)
where
    S: for<'a> Sampler<
            Qubo<i64>,
            Stats = Work,
            Sample<'a> = planning_qubo::Sample<'a, i64>,
            Error = SampleError,
        >,
{
    let mut steps = 0;
    let mut status = {
        let run = sampler
            .sample(qubo, Budget::Steps(slice))
            .expect("valid model");
        steps += u64::from(run.stats.steps);

        run.status
    };

    while status != Status::Finished {
        let run = sampler.resume(Budget::Steps(slice)).expect("a run exists");
        assert!(run.stats.steps <= slice);
        steps += u64::from(run.stats.steps);
        status = run.status;
    }

    let run = sampler.resume(Unlimited).expect("a run exists");

    (run.sample.bits.to_vec(), run.sample.energy, steps)
}

/// Annealing stops after exactly `n` proposals, for a closure and for a `tempering-core` budget.
#[test]
fn annealing_runs_exactly_the_limit() {
    let qubo = assignment_model();
    let mut sampler = annealer(42);

    for limit in [0_u32, 1, 7, 11, 35] {
        let mut closure = |spent: &Work| spent.steps >= limit;
        let run = sampler.sample(&qubo, &mut closure).expect("valid model");
        assert_eq!((run.stats.steps, run.status), (limit, Status::OutOfBudget));

        let run = sampler
            .sample(&qubo, Budget::Steps(limit))
            .expect("valid model");
        assert_eq!(run.stats, Work::new(limit, limit, u64::from(limit)));
        assert_eq!(run.status, Status::OutOfBudget);
    }
}

/// Tempering stops after exactly `n` proposals, summed over the replicas.
#[test]
fn tempering_runs_exactly_the_limit() {
    let qubo = assignment_model();
    let mut sampler = temperer(42);

    for limit in [0_u32, 1, 11, 12, 100] {
        let run = sampler
            .sample(&qubo, Budget::Evaluations(limit))
            .expect("valid model");

        assert_eq!((run.stats.steps, run.status), (limit, Status::OutOfBudget));
    }
}

/// A run without a budget does one proposal per variable, sweep and replica.
#[test]
fn unlimited_runs_do_all_the_work() {
    let qubo = assignment_model();
    let per_sweep = variables(&qubo);

    let mut sampler = annealer(1);
    let run = sampler.sample(&qubo, Unlimited).expect("valid model");
    assert_eq!(run.status, Status::Finished);
    assert_eq!(u64::from(run.stats.steps), 50 * per_sweep);

    let mut sampler = temperer(1);
    let run = sampler.sample(&qubo, Unlimited).expect("valid model");
    let replicas = u64::try_from(REPLICAS).expect("few replicas");
    assert_eq!(run.status, Status::Finished);
    assert_eq!(u64::from(run.stats.steps), replicas * 30 * per_sweep);
}

/// Annealing in slices of any size gives the sample of one run.
#[test]
fn annealing_slices_match_one_run() {
    let qubo = assignment_model();
    let whole = sliced(&mut annealer(9), &qubo, u32::MAX);

    for slice in [1, 7, 11, 64] {
        assert_eq!(sliced(&mut annealer(9), &qubo, slice), whole);
    }

    assert_eq!(whole.1, qubo.energy(&whole.0));
}

/// Tempering in slices of any size gives the sample of one run.
#[test]
fn tempering_slices_match_one_run() {
    let qubo = assignment_model();
    let whole = sliced(&mut temperer(9), &qubo, u32::MAX);

    for slice in [1, 5, 44, 300] {
        assert_eq!(sliced(&mut temperer(9), &qubo, slice), whole);
    }

    assert_eq!(whole.1, qubo.energy(&whole.0));
    assert_eq!(whole.1, ground_energy(&qubo));
}

/// Resuming a finished run does no work and returns the same sample.
#[test]
fn resuming_a_finished_run_does_no_work() {
    let qubo = assignment_model();
    let mut sampler = annealer(3);

    let first = sampler.sample(&qubo, Unlimited).expect("valid model");
    let (bits, energy) = (first.sample.bits.to_vec(), first.sample.energy);

    for _ in 0..2 {
        let again = sampler.resume(Budget::Steps(0)).expect("a run exists");

        assert_eq!((again.status, again.stats), (Status::Finished, Work::ZERO));
        assert_eq!(
            (again.sample.bits, again.sample.energy),
            (&bits[..], energy)
        );
    }
}

/// There is nothing to resume before the first run.
#[test]
fn resume_needs_a_run() {
    assert_eq!(
        annealer(0).resume(Unlimited).map(|run| run.status),
        Err(SampleError::NothingToResume)
    );
    assert_eq!(
        temperer(0).resume(Unlimited).map(|run| run.status),
        Err(SampleError::NothingToResume)
    );
}

/// A model without variables has no work: its runs finish at once with the offset.
#[test]
fn an_empty_model_finishes_without_work() {
    let mut qubo = Qubo::<i64>::new(0);
    qubo.add_offset(-4);

    let mut sampler = annealer(5);
    let run = sampler
        .sample(&qubo, Budget::Steps(0))
        .expect("valid model");
    assert_eq!((run.status, run.stats), (Status::Finished, Work::ZERO));
    assert_eq!((run.sample.bits.len(), run.sample.energy), (0, -4));

    let mut sampler = temperer(5);
    let run = sampler.sample(&qubo, Unlimited).expect("valid model");
    assert_eq!((run.status, run.stats), (Status::Finished, Work::ZERO));
    assert_eq!((run.sample.bits.len(), run.sample.energy), (0, -4));
}

/// The floating-point path obeys budgets too, and a sliced run matches a whole one.
#[test]
fn real_coefficients_follow_the_same_rules() {
    let qubo = real_model();
    let rng = || Xoshiro256PlusPlus::seed_from_u64(11);
    let settings = Settings::between(40, 60.0, 0.2).expect("valid temperatures");

    let mut whole = Annealing::new(rng(), settings);
    let expected = whole.sample(&qubo, Unlimited).expect("valid model");
    let (bits, energy) = (expected.sample.bits.to_vec(), expected.sample.energy);

    let mut sampler = Annealing::new(rng(), settings);
    let mut status = sampler
        .sample(&qubo, Budget::Steps(13))
        .expect("valid model")
        .status;

    while status == Status::OutOfBudget {
        status = sampler
            .resume(Budget::Steps(13))
            .expect("a run exists")
            .status;
    }

    let run = sampler.resume(Unlimited).expect("a run exists");
    assert_eq!(run.sample.bits, &bits[..]);
    assert!((run.sample.energy - energy).abs() < 1.0e-9);
    assert!((energy - qubo.energy(&bits)).abs() < 1.0e-9);

    let mut tempering = Tempering::<_, f64, 3>::seeded(2, settings);
    let run = tempering.sample(&qubo, Unlimited).expect("valid model");
    assert!((run.sample.energy - qubo.energy(run.sample.bits)).abs() < 1.0e-9);
}
