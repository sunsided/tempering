//! All fields and energies of a batch of replicas, on the CPU path and on ArrayFire.
//!
//! Two models, the 8-by-8 assignment (64 variables, 14 neighbors each) and a 32-by-32
//! assignment (1024 variables, 62 neighbors each), at a small and a large batch. The
//! throughput is replicas per second. The ArrayFire benchmarks run only where `libaf`
//! links; the `break_even` example prints the full table.
//!
//! ```text
//! AF_PATH=/opt/arrayfire cargo bench -p tempering-qubo-arrayfire --features arrayfire
//! ```

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use planning_qubo::assignment;
use rand_core::Rng;
use tempering::qubo::Model;
use tempering::rng::SplitMix64;
use tempering_qubo_arrayfire::{BatchEnergy, Cpu, Replicas};

/// Seed of every model and batch.
const SEED: u64 = 7;

/// The batch sizes of each model.
const BATCHES: [usize; 2] = [8, 256];

/// Returns the model of assigning `size` tasks to `size` agents, costs from 1 to 20.
fn assignment_model(size: usize) -> Model<i64> {
    let mut rng = SplitMix64::new(SEED);
    let costs: Vec<Vec<i64>> = (0..size)
        .map(|_| {
            (0..size)
                .map(|_| i64::from(rng.next_u32() % 20) + 1)
                .collect()
        })
        .collect();
    let encoding = assignment::encode(&costs, &vec![1; size], 21).expect("square cost matrix");

    Model::from(encoding.problem().qubo())
}

/// Returns `count` uniformly random replicas of `variables` variables.
fn random_replicas(variables: usize, count: usize) -> Replicas {
    let mut rng = SplitMix64::new(SEED);
    let mut replicas = Replicas::new(variables, 0);

    for _ in 0..count {
        let bits: Vec<bool> = (0..variables).map(|_| rng.next_u32() & 1 == 1).collect();
        replicas.push(&bits);
    }

    replicas
}

/// Benchmarks one [`BatchEnergy::fields`] call of `backend` under `name`.
fn bench_backend(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    backend: &mut impl BatchEnergy,
    replicas: &Replicas,
) {
    let mut fields = vec![0.0; replicas.values().len()];
    let mut energies = vec![0.0; replicas.count()];

    group.bench_function(BenchmarkId::new(name, replicas.count()), |bencher| {
        bencher.iter(|| backend.fields(black_box(replicas), &mut fields, &mut energies));
    });
}

/// Benchmarks both paths on the assignment of `size` tasks.
fn bench_model(criterion: &mut Criterion, size: usize) {
    let model = assignment_model(size);
    let mut group = criterion.benchmark_group(format!("assignment_{size}x{size}"));
    group.measurement_time(Duration::from_secs(2));

    for count in BATCHES {
        let replicas = random_replicas(model.len(), count);
        group.throughput(Throughput::Elements(
            u64::try_from(count).expect("small batch"),
        ));

        bench_backend(&mut group, "cpu", &mut Cpu::new(&model), &replicas);
        bench_device(&mut group, &model, &replicas);
    }

    group.finish();
}

/// Benchmarks the ArrayFire backend on its default device.
#[cfg(arrayfire_linked)]
fn bench_device(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    model: &Model<i64>,
    replicas: &Replicas,
) {
    let mut device = tempering_qubo_arrayfire::ArrayFire::new(model);

    bench_backend(group, "arrayfire", &mut device, replicas);
}

/// Skips the ArrayFire backend: `libaf` does not link.
#[cfg(not(arrayfire_linked))]
fn bench_device(
    _group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    _model: &Model<i64>,
    _replicas: &Replicas,
) {
}

/// Benchmarks the 8-by-8 and the 32-by-32 assignment.
fn batched(criterion: &mut Criterion) {
    bench_model(criterion, 8);
    bench_model(criterion, 32);
}

criterion_group!(benches, batched);
criterion_main!(benches);
