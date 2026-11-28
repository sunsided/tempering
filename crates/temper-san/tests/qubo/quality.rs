//! The samplers find ground states, and their workspaces move between threads.

use planning_qubo::{Sampler, Unlimited, assignment};
use temper_san::qubo::{Annealing, Order, Settings, Tempering};
use temper_san::rng::Xoshiro256PlusPlus;

use crate::support::{
    IntegerAnnealing, IntegerTempering, annealer, assignment_model, ground_energy, temperer,
};

/// Asserts at compile time that `T` can be sent to another thread.
fn assert_send<T: Send>() {}

/// Each thread owns its sampler, so samplers must be `Send`.
#[test]
fn samplers_are_send() {
    assert_send::<IntegerAnnealing>();
    assert_send::<IntegerTempering>();
}

/// Annealing reaches the ground state of the assignment model for most seeds.
#[test]
fn annealing_finds_the_ground_state() {
    let qubo = assignment_model();
    let ground = ground_energy(&qubo);

    let hits = (0..20)
        .filter(|&seed| {
            let rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut sampler = Annealing::new(rng, Settings::from_model(400));
            let run = sampler.sample(&qubo, Unlimited).expect("valid model");

            assert!(run.sample.energy >= ground);
            assert_eq!(run.sample.energy, qubo.energy(run.sample.bits));

            run.sample.energy == ground
        })
        .count();

    assert!(
        hits >= 15,
        "only {hits} of 20 seeds reached the ground state"
    );
}

/// Tempering reaches the ground state of the assignment model for every seed tried.
#[test]
fn tempering_finds_the_ground_state() {
    let qubo = assignment_model();
    let ground = ground_energy(&qubo);

    for seed in 0..20 {
        let mut sampler = Tempering::<_, i64, 4>::seeded(seed, Settings::from_model(100));
        let run = sampler.sample(&qubo, Unlimited).expect("valid model");

        assert_eq!(run.sample.energy, ground, "seed {seed}");
        assert_eq!(run.sample.energy, qubo.energy(run.sample.bits));
    }
}

/// Uniformly random flips reach the ground state as well.
#[test]
fn uniform_flips_find_the_ground_state() {
    let qubo = assignment_model();
    let settings = Settings::from_model(200).with_order(Order::Uniform);
    let rng = Xoshiro256PlusPlus::seed_from_u64(4);

    let mut sampler = Annealing::new(rng, settings);
    let run = sampler.sample(&qubo, Unlimited).expect("valid model");

    assert_eq!(run.sample.energy, ground_energy(&qubo));
}

/// A sampler serves one model after the other, of different sizes.
#[test]
fn a_sampler_is_reused_across_models() {
    let small = assignment::encode(&[[4, 1], [2, 3]], &[1, 1], 11).expect("rows match");
    let large = assignment_model();
    let mut annealing = annealer(8);
    let mut tempering = temperer(8);

    for _ in 0..2 {
        let run = tempering.sample(&large, Unlimited).expect("valid model");
        assert_eq!(run.sample.energy, ground_energy(&large));

        let run = tempering
            .sample(small.problem().qubo(), Unlimited)
            .expect("valid model");
        assert_eq!(small.decode(run.sample.bits).cost, 3);

        let run = annealing
            .sample(small.problem().qubo(), Unlimited)
            .expect("valid model");
        assert_eq!(small.decode(run.sample.bits).agents, [Some(1), Some(0)]);
    }

    let outcomes = annealing.outcomes().expect("a run exists");
    assert_eq!(outcomes.proposals(), 50 * 4);
    assert!(tempering.exchanges(0).expect("a run exists").attempted > 0);
}

/// The whole pipeline: encode, sample on the tempering engine, decode a feasible optimum.
#[test]
fn decoded_samples_are_feasible_optima() {
    let costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]];
    let encoding = assignment::encode(&costs, &[2, 1, 1], 30).expect("rows match");

    let mut sampler = Tempering::<_, i64, 4>::seeded(1, Settings::from_model(40));
    let run = sampler
        .sample(encoding.problem().qubo(), Unlimited)
        .expect("valid model");
    let decoded = encoding.decode(run.sample.bits);

    assert!(decoded.is_feasible(), "{:?}", decoded.violations);
    assert_eq!(decoded.cost, 5);
}
