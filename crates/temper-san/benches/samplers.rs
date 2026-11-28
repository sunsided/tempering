//! What a flip proposal costs on four engines.
//!
//! Every benchmark runs complete sampler runs with the same number of flip proposals on
//! the same model, so the throughput is proposals per second:
//!
//! 1. `planning_qubo`: the simulated annealing of `planning-qubo`, which sums the row of
//!    a variable for every proposal.
//! 2. `annealing`: [`Annealing`], which reads a cached field per proposal and walks the
//!    row only for an accepted flip.
//! 3. `tempering`: [`Tempering`] with four replicas and a quarter of the sweeps each.
//! 4. `factor_graph`: a plain annealer over the QUBO as a `temper_san::factors` graph, which
//!    evaluates every term around a variable twice per proposal. This is the general
//!    path for energies that are not purely quadratic, not a fast one.
//!
//! Two models: the 64 variables of an 8-by-8 assignment problem, where every variable has
//! 14 neighbors, and a random model with 256 variables and about 77 neighbors each.
//!
//! ```text
//! cargo bench -p temper-san --features qubo --bench samplers
//! ```

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use planning_qubo::{Qubo, Sampler, Schedule, SimulatedAnnealing, Unlimited, assignment};
use rand_core::Rng;
use temper_san::factors::{FactorGraph, Incidence};
use temper_san::qubo::Tempered as _;
use temper_san::qubo::factors::{incidence_entries, terms};
use temper_san::qubo::{Annealing, Flips, Model, Settings, Tempering};
use temper_san::rng::{SplitMix64, Xoshiro256PlusPlus};
use temper_san::{Annealer, Budget, Symmetric};

/// Seed of every model and sampler in the benchmark.
const SEED: u64 = 7;

/// Sweeps of a single-replica run.
const SWEEPS: u32 = 400;

/// Replicas of the tempering run, which does `SWEEPS / 4` sweeps per replica.
const REPLICAS: usize = 4;

/// The QUBO of an assignment of eight tasks to eight agents, with a tight penalty.
fn assignment_model() -> Qubo<i64> {
    let mut rng = SplitMix64::new(SEED);
    let costs: [[i64; 8]; 8] =
        core::array::from_fn(|_| core::array::from_fn(|_| i64::from(rng.next_u32() % 20) + 1));
    let encoding = assignment::encode(&costs, &[1; 8], 21).expect("square cost matrix");

    encoding.problem().qubo().clone()
}

/// A random QUBO with 256 variables in which three of ten pairs are coupled.
fn dense_model() -> Qubo<i64> {
    let mut rng = SplitMix64::new(SEED);
    let mut qubo = Qubo::new(256);

    for i in 0..256 {
        qubo.add_linear(i, i64::from(rng.next_u32() % 41) - 20);

        for j in i + 1..256 {
            if rng.next_u32() % 10 < 3 {
                qubo.add_quadratic(i, j, i64::from(rng.next_u32() % 41) - 20);
            }
        }
    }

    qubo
}

/// Anneals `qubo` as a factor graph for `SWEEPS` sweeps and returns the best energy.
fn anneal_factor_graph(qubo: &Qubo<i64>) -> i64 {
    let variables = qubo.num_variables();
    let terms = terms(qubo);
    let mut offsets = vec![0; variables + 1];
    let mut entries = vec![0; incidence_entries(&terms)];
    let mut values = vec![false; variables];

    let incidence =
        Incidence::build(&terms, variables, &mut offsets, &mut entries).expect("sized buffers");
    let mut graph = FactorGraph::new(&mut values, &terms, incidence).expect("consistent parts");

    let steps = u64::from(SWEEPS) * variables as u64;
    let (hot, cold) = Model::from(qubo).temperature_range();
    let cooling = i64::cooling(
        i64::temperature(hot).expect("valid temperature"),
        i64::temperature(cold).expect("valid temperature"),
        steps,
    )
    .expect("hot is above cold");

    let mut flips = Symmetric(Flips::in_order());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut annealer = Annealer::new(cooling, &graph)
        .expect("finite energy")
        .with_step_limit(steps);

    annealer
        .advance(
            &mut graph,
            &mut flips,
            &mut rng,
            &mut Budget::Steps(u32::MAX),
        )
        .expect("valid run");

    annealer.state().best_energy
}

/// Benchmarks the four engines on `qubo`.
fn bench_model(criterion: &mut Criterion, name: &str, qubo: &Qubo<i64>) {
    let proposals = u64::from(SWEEPS) * qubo.num_variables() as u64;
    let rng = || Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut group = criterion.benchmark_group(name);
    group.throughput(Throughput::Elements(proposals));

    let mut reference = SimulatedAnnealing::<_, i64>::new(rng(), Schedule::from_model(SWEEPS));
    group.bench_function(BenchmarkId::from_parameter("planning_qubo"), |bencher| {
        bencher.iter(|| {
            let run = reference.sample(black_box(qubo), Unlimited);

            run.expect("any model").sample.energy
        });
    });

    let mut annealing = Annealing::<_, i64>::new(rng(), Settings::from_model(SWEEPS));
    group.bench_function(BenchmarkId::from_parameter("annealing"), |bencher| {
        bencher.iter(|| {
            let run = annealing.sample(black_box(qubo), Unlimited);

            run.expect("valid model").sample.energy
        });
    });

    let settings = Settings::from_model(SWEEPS / 4);
    let mut tempering = Tempering::<_, i64, REPLICAS>::seeded(SEED, settings);
    group.bench_function(BenchmarkId::from_parameter("tempering"), |bencher| {
        bencher.iter(|| {
            let run = tempering.sample(black_box(qubo), Unlimited);

            run.expect("valid model").sample.energy
        });
    });

    group.bench_function(BenchmarkId::from_parameter("factor_graph"), |bencher| {
        bencher.iter(|| anneal_factor_graph(black_box(qubo)));
    });

    group.finish();
}

/// Benchmarks both models.
fn samplers(criterion: &mut Criterion) {
    bench_model(criterion, "assignment_8x8", &assignment_model());
    bench_model(criterion, "dense_256", &dense_model());
}

criterion_group!(benches, samplers);
criterion_main!(benches);
