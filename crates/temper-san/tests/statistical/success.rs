//! Success rates of the shipped methods on the 20-city reference tour.

use core::num::NonZeroU32;

use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, Budget, Geometric, LamSwartz, ParallelTempering, ReversibleProblem, Symmetric,
    geometric_ladder,
};

use crate::tour::{OPTIMUM, Tour, TwoOpt};

/// Number of energy evaluations each run may spend.
const EVALUATIONS: u32 = 50_000;

/// Number of independent runs, one per seed.
const RUNS: u64 = 100;

/// Number of runs that must succeed.
const REQUIRED: usize = 95;

/// A run succeeds if its best tour is at most this long: within 5 % of the optimum.
const TARGET: f64 = 1.05 * OPTIMUM;

/// Temperature at the start of a cooling run: about the length of a long leg.
const HOT: f64 = 2.0;

/// Temperature at the end of a cooling run: far below the smallest possible improvement.
const COLD: f64 = 0.02;

/// Runs `method` once per seed and asserts that enough runs reach the target.
///
/// `method` receives the generator of its run and a shuffled start tour, and returns the
/// length of the best tour it found.
fn assert_success_rate(name: &str, mut method: impl FnMut(Xoshiro256PlusPlus, Tour) -> f64) {
    let mut missed = Vec::new();

    for seed in 0..RUNS {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let tour = Tour::shuffled(&mut rng);
        let best = method(rng, tour);

        if best > TARGET {
            missed.push((seed, best));
        }
    }

    let succeeded = usize::try_from(RUNS).expect("100 fits into usize") - missed.len();

    assert!(
        succeeded >= REQUIRED,
        "{name}: {succeeded} of {RUNS} runs reached {TARGET}, {REQUIRED} required; \
         missed (seed, best length): {missed:?}"
    );
}

/// Simulated annealing with geometric cooling reaches 1.05 times the optimum in at least
/// 95 of 100 runs of 50 000 evaluations.
#[test]
#[ignore = "statistical; run by the nightly workflow"]
fn geometric_annealing_succeeds_on_the_reference_tour() {
    assert_success_rate("geometric annealing", |mut rng, mut tour| {
        let cooling = Geometric::between(HOT, COLD, u64::from(EVALUATIONS)).unwrap();
        let mut annealer = Annealer::with_checkpoint(cooling, &tour, tour.clone()).unwrap();

        annealer
            .advance(
                &mut tour,
                &mut Symmetric(TwoOpt),
                &mut rng,
                &mut Budget::Evaluations(EVALUATIONS),
            )
            .unwrap();
        annealer.restore_best(&mut tour);

        let length = ReversibleProblem::energy(&tour);

        // The checkpoint holds a real tour whose length is the tracked best energy, up to
        // the rounding of 50 000 accumulated deltas.
        assert!(tour.is_round_trip());
        assert!((length - annealer.state().best_energy).abs() < 1.0e-9);

        length
    });
}

/// Threshold accepting with the same budget and a geometrically shrinking threshold meets
/// the same bar.
#[test]
#[ignore = "statistical; run by the nightly workflow"]
fn threshold_accepting_succeeds_on_the_reference_tour() {
    assert_success_rate("threshold accepting", |mut rng, mut tour| {
        let thresholds = Geometric::between(HOT, COLD, u64::from(EVALUATIONS)).unwrap();
        let mut annealer = Annealer::threshold_accepting(thresholds, &tour).unwrap();

        annealer
            .advance(
                &mut tour,
                &mut Symmetric(TwoOpt),
                &mut rng,
                &mut Budget::Evaluations(EVALUATIONS),
            )
            .unwrap();

        annealer.state().best_energy
    });
}

/// Adaptive cooling, which only gets a start temperature and the length of the run, meets
/// the same bar.
#[test]
#[ignore = "statistical; run by the nightly workflow"]
fn adaptive_annealing_succeeds_on_the_reference_tour() {
    assert_success_rate("adaptive annealing", |mut rng, mut tour| {
        let cooling = LamSwartz::new(HOT, u64::from(EVALUATIONS)).unwrap();
        let mut annealer = Annealer::new(cooling, &tour).unwrap();

        annealer
            .advance(
                &mut tour,
                &mut Symmetric(TwoOpt),
                &mut rng,
                &mut Budget::Evaluations(EVALUATIONS),
            )
            .unwrap();

        annealer.state().best_energy
    });
}

/// Parallel tempering with four replicas shares the same total budget between its rungs
/// and meets the same bar.
#[test]
#[ignore = "statistical; run by the nightly workflow"]
fn parallel_tempering_succeeds_on_the_reference_tour() {
    assert_success_rate("parallel tempering", |rng, tour| {
        let mut rngs = rng.streams::<5>();
        let (swap_rng, lanes) = rngs.split_first_mut().unwrap();
        let lanes: &mut [Xoshiro256PlusPlus; 4] = lanes.try_into().unwrap();
        let mut replicas = [tour.clone(), tour.clone(), tour.clone(), tour];
        let ladder = geometric_ladder(0.05, HOT).unwrap();
        let sweep = NonZeroU32::new(20).unwrap();
        let mut run = ParallelTempering::new(ladder, sweep, &replicas).unwrap();

        run.advance(
            &mut replicas,
            &mut [Symmetric(TwoOpt); 4],
            lanes,
            swap_rng,
            &mut Budget::Evaluations(EVALUATIONS),
        )
        .unwrap();

        run.best_energy()
    });
}
