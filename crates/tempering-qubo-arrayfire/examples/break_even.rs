//! Where a batched dense evaluation on ArrayFire overtakes the sparse CPU path.
//!
//! For each model and batch size, the example times all local fields and energies of the
//! batch three ways and prints the time per replica:
//!
//! - `gather`: [`QuboState::set_bits`] per replica, the full refresh of `tempering::qubo`,
//!   one row sum per variable.
//! - `CPU`: the [`Cpu`] backend, which scatters the row of every set variable.
//! - `AF`: one [`BatchEnergy::fields`] call on the active ArrayFire backend, where `libaf`
//!   links, after a check that it agrees with the CPU path.
//!
//! The last columns compare the CPU backend with ArrayFire. For scale, the `sweep` column
//! is what a sampler pays instead: one sweep of single-bit flips of an [`Annealing`] run
//! (averaged over a whole run, hot to cold), which keeps the fields up to date flip by
//! flip and never needs a full evaluation.
//!
//! The models: the 8-by-8 assignment of the `tempering::qubo` example (64 variables, 14
//! neighbors each), larger assignments with 256 and 1024 variables, and a fully coupled
//! random model with 1024 variables.
//!
//! ```text
//! AF_PATH=/opt/arrayfire cargo run --release -p tempering-qubo-arrayfire --features arrayfire --example break_even
//! ```
//!
//! `AF_BACKEND=cpu`, `cuda` or `opencl` selects the ArrayFire backend; the default is
//! ArrayFire's own choice, which prefers a GPU.

use std::hint::black_box;
use std::time::{Duration, Instant};

use planning_qubo::{Qubo, Sampler, Unlimited, assignment};
use rand_core::Rng;
use tempering::qubo::{Annealing, Model, QuboState, Settings};
use tempering::rng::{SplitMix64, Xoshiro256PlusPlus};
use tempering_qubo_arrayfire::{BatchEnergy, Cpu, Replicas};

/// The batch sizes every model is timed at.
const BATCHES: [usize; 7] = [1, 8, 32, 128, 512, 1024, 2048];

/// The least time spent on each measurement, so that short calls repeat often enough.
const MEASUREMENT: Duration = Duration::from_millis(300);

/// The number of sweeps of the annealing run that the `sweep` column averages over.
const SWEEPS: u32 = 100;

/// Seed of every model and batch.
const SEED: u64 = 2026;

/// A model to time, with the name it is printed under.
struct Instance {
    /// The name of the row group in the table.
    name: &'static str,
    /// The QUBO, for the annealing sweep.
    qubo: Qubo<i64>,
    /// The model of the QUBO.
    model: Model<i64>,
}

impl Instance {
    /// Creates the instance of `qubo`.
    fn new(name: &'static str, qubo: Qubo<i64>) -> Self {
        let model = Model::from(&qubo);

        Self { name, qubo, model }
    }
}

/// Times every model at every batch size and prints the table.
fn main() {
    device::select();
    println!("ArrayFire: {}\n", device::describe());
    println!(
        "{:<20} {:>5} {:>9} {:>10} {:>10} {:>10} {:>7}  faster",
        "model (µs/replica)", "R", "pairs/var", "gather", "CPU", "AF", "CPU/AF"
    );

    for instance in instances() {
        println!(
            "{:<20} sweep: {:.2} µs per replica",
            instance.name,
            sweep_per_replica(&instance.qubo)
        );

        for replicas in BATCHES {
            print_row(&instance, replicas);
        }

        println!();
    }
}

/// Times one model at one batch size on both paths and prints the row.
fn print_row(instance: &Instance, count: usize) {
    let variables = instance.model.len();
    let replicas = random_replicas(variables, count);
    let gather_time = gather_per_replica(&instance.model, &replicas);
    let mut cpu = Cpu::new(&instance.model);
    let cpu_time = per_replica(&mut cpu, &replicas);
    let device_time = device::time(&instance.model, &replicas, &mut cpu);
    let pairs = instance.model.row(0).len();

    let (device_column, ratio, faster) = match device_time {
        Some(time) => {
            let ratio = cpu_time / time;
            let faster = if ratio > 1.0 { "ArrayFire" } else { "CPU" };
            (format!("{time:>10.2}"), format!("{ratio:>7.2}"), faster)
        }
        None => (format!("{:>10}", "-"), format!("{:>7}", "-"), "-"),
    };

    println!(
        "{:<20} {count:>5} {pairs:>9} {gather_time:>10.2} {cpu_time:>10.2} {device_column} {ratio}  {faster}",
        instance.name
    );
}

/// Returns the models of the table.
fn instances() -> Vec<Instance> {
    vec![
        Instance::new("assignment 8x8", assignment_qubo(8)),
        Instance::new("assignment 16x16", assignment_qubo(16)),
        Instance::new("assignment 32x32", assignment_qubo(32)),
        Instance::new("dense random 1024", dense_qubo(1024)),
    ]
}

/// Returns the model of assigning `size` tasks to `size` agents, costs from 1 to 20.
fn assignment_qubo(size: usize) -> Qubo<i64> {
    let mut rng = SplitMix64::new(SEED);
    let costs: Vec<Vec<i64>> = (0..size)
        .map(|_| {
            (0..size)
                .map(|_| i64::from(rng.next_u32() % 20) + 1)
                .collect()
        })
        .collect();
    let encoding = assignment::encode(&costs, &vec![1; size], 21).expect("square cost matrix");

    encoding.problem().qubo().clone()
}

/// Returns a model of `variables` variables in which every pair is coupled, with
/// coefficients from -20 to 20.
fn dense_qubo(variables: usize) -> Qubo<i64> {
    let mut rng = SplitMix64::new(SEED);
    let mut qubo = Qubo::new(variables);

    for i in 0..variables {
        qubo.add_linear(i, i64::from(rng.next_u32() % 41) - 20);

        for j in i + 1..variables {
            qubo.add_quadratic(i, j, i64::from(rng.next_u32() % 41) - 20);
        }
    }

    qubo
}

/// Returns `count` uniformly random replicas of `variables` variables.
fn random_replicas(variables: usize, count: usize) -> Replicas {
    let mut rng = SplitMix64::new(SEED);
    let mut replicas = Replicas::new(variables, 0);
    let mut bits = vec![false; variables];

    for _ in 0..count {
        for bit in &mut bits {
            *bit = rng.next_u32() & 1 == 1;
        }

        replicas.push(&bits);
    }

    replicas
}

/// Returns the microseconds per replica of one [`BatchEnergy::fields`] call on `backend`.
fn per_replica(backend: &mut impl BatchEnergy, replicas: &Replicas) -> f64 {
    let mut fields = vec![0.0; replicas.values().len()];
    let mut energies = vec![0.0; replicas.count()];
    backend.fields(replicas, &mut fields, &mut energies);

    let start = Instant::now();
    let mut calls = 0_u32;

    while start.elapsed() < MEASUREMENT {
        backend.fields(black_box(replicas), &mut fields, &mut energies);
        black_box(&energies);
        calls += 1;
    }

    let replica_count = f64::from(u32::try_from(replicas.count()).expect("small batch"));

    start.elapsed().as_secs_f64() * 1.0e6 / (f64::from(calls) * replica_count)
}

/// Returns the microseconds of one sweep of an annealing run on `qubo`, over a whole run.
fn sweep_per_replica(qubo: &Qubo<i64>) -> f64 {
    let mut sampler = Annealing::new(
        Xoshiro256PlusPlus::seed_from_u64(SEED),
        Settings::from_model(SWEEPS),
    );
    let start = Instant::now();
    let mut runs = 0_u32;

    while start.elapsed() < MEASUREMENT {
        black_box(
            sampler
                .sample(black_box(qubo), Unlimited)
                .expect("valid model"),
        );
        runs += 1;
    }

    start.elapsed().as_secs_f64() * 1.0e6 / f64::from(runs * SWEEPS)
}

/// Returns the microseconds per replica of refreshing a [`QuboState`] to each replica.
fn gather_per_replica(model: &Model<i64>, replicas: &Replicas) -> f64 {
    let assignments: Vec<Vec<bool>> = (0..replicas.count())
        .map(|replica| {
            replicas
                .replica(replica)
                .iter()
                .map(|&value| value > 0.5)
                .collect()
        })
        .collect();
    let mut state = QuboState::new(model);
    let start = Instant::now();
    let mut rounds = 0_u32;

    while start.elapsed() < MEASUREMENT {
        for bits in &assignments {
            state.set_bits(black_box(bits));
        }

        black_box(state.bits());
        rounds += 1;
    }

    let replica_count = f64::from(u32::try_from(replicas.count()).expect("small batch"));

    start.elapsed().as_secs_f64() * 1.0e6 / (f64::from(rounds) * replica_count)
}

/// Evaluates `replicas` with `backend` and returns the fields and energies.
#[cfg_attr(
    not(arrayfire_linked),
    expect(dead_code, reason = "only the device run compares results")
)]
fn evaluate(backend: &mut impl BatchEnergy, replicas: &Replicas) -> (Vec<f32>, Vec<f32>) {
    let mut fields = vec![0.0; replicas.values().len()];
    let mut energies = vec![0.0; replicas.count()];
    backend.fields(replicas, &mut fields, &mut energies);

    (fields, energies)
}

/// The ArrayFire side of the table, where `libaf` links.
#[cfg(arrayfire_linked)]
mod device {
    use tempering::qubo::Model;
    use tempering_qubo_arrayfire::arrayfire::{self, Backend};
    use tempering_qubo_arrayfire::{ArrayFire, Cpu, Replicas};

    use crate::{evaluate, per_replica};

    /// Selects the backend named by `AF_BACKEND`, or keeps ArrayFire's default.
    pub fn select() {
        let backend = match std::env::var("AF_BACKEND").as_deref() {
            Ok("cpu") => Some(Backend::CPU),
            Ok("cuda") => Some(Backend::CUDA),
            Ok("opencl") => Some(Backend::OPENCL),
            _ => None,
        };

        if let Some(backend) = backend {
            arrayfire::set_backend(backend);
        }
    }

    /// Returns the active backend and device.
    pub fn describe() -> String {
        let (name, platform, toolkit, compute) = arrayfire::device_info();

        format!(
            "{:?} backend, {name} ({platform}, {toolkit}, {compute})",
            arrayfire::get_active_backend()
        )
    }

    /// Checks that the device agrees with `cpu`, then returns its microseconds per replica.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "None is the answer of the build without libaf"
    )]
    pub fn time(
        model: &Model<i64>,
        replicas: &Replicas,
        cpu: &mut Cpu<i64, &Model<i64>>,
    ) -> Option<f64> {
        let mut device = ArrayFire::new(model);
        let (fields, energies) = evaluate(&mut device, replicas);
        assert_eq!(
            (fields, energies),
            evaluate(cpu, replicas),
            "both paths agree"
        );

        Some(per_replica(&mut device, replicas))
    }
}

/// The ArrayFire side of the table, where `libaf` does not link: no device column.
#[cfg(not(arrayfire_linked))]
mod device {
    use tempering::qubo::Model;
    use tempering_qubo_arrayfire::{Cpu, Replicas};

    /// Does nothing: there is no backend to select.
    pub fn select() {}

    /// Says why there is no device column.
    pub fn describe() -> String {
        String::from("not linked (build with --features arrayfire and libaf installed)")
    }

    /// Returns `None`: there is no device to time.
    pub fn time(
        _model: &Model<i64>,
        _replicas: &Replicas,
        _cpu: &mut Cpu<i64, &Model<i64>>,
    ) -> Option<f64> {
        None
    }
}
