//! An assignment problem from encoding to plan, on three samplers.
//!
//! `planning-qubo` encodes "eight tasks for eight agents, one task each" as a QUBO with 64
//! variables and decodes samples back into assignments. This example samples that model
//! with the simulated annealing of `planning-qubo` itself and with the two samplers of this
//! crate, at the same number of flip proposals per run, and reports how often each one
//! returns a feasible and an optimal assignment over many seeds. It does so for two
//! penalty weights, because with single-bit flips the weight decides more than the sampler
//! does. The samplers of this crate then run once more with group moves, which reassign a
//! task or exchange the agents of two tasks without breaking a constraint, and are no
//! longer at the mercy of the weight.
//!
//! It then runs one tempering sample the way a game or a control loop would: a fixed
//! number of proposals per frame, resumed until the run is finished.
//!
//! ```text
//! cargo run --release -p temper-san --features qubo --example qubo_assignment
//! ```

use planning_qubo::assignment::{self, Encoding};
use planning_qubo::{Qubo, Sample, Sampler, Schedule, SimulatedAnnealing, Status, Unlimited};
use rand_core::Rng;
use temper_san::Budget;
use temper_san::qubo::{Annealing, Groups, Settings, Tempering};
use temper_san::rng::{SplitMix64, Xoshiro256PlusPlus};

/// The number of tasks and of agents.
const SIZE: usize = 8;

/// The number of seeds each sampler is run with.
const SEEDS: u64 = 100;

/// The number of replicas of the tempering sampler.
const REPLICAS: usize = 8;

/// The number of sweeps of a tempering run, per replica.
const TEMPERING_SWEEPS: u32 = 250;

/// The number of sweeps of an annealing run: as many flip proposals as a tempering run of
/// [`REPLICAS`] replicas.
const ANNEALING_SWEEPS: u32 = TEMPERING_SWEEPS * 8;

/// The number of flip proposals per frame of the sliced run.
const FRAME: u32 = 4_000;

/// A cost matrix with entries from 1 to 20, the same on every run.
fn costs() -> [[i64; SIZE]; SIZE] {
    let mut rng = SplitMix64::new(2026);

    core::array::from_fn(|_| core::array::from_fn(|_| i64::from(rng.next_u32() % 20) + 1))
}

/// Returns the cost of the cheapest one-to-one assignment, by trying all of them.
fn optimum(costs: &[[i64; SIZE]; SIZE]) -> i64 {
    cheapest_completion(costs, 0, &mut [false; SIZE])
}

/// Returns the cheapest way to assign the tasks from `task` on to the agents not yet `taken`.
fn cheapest_completion(costs: &[[i64; SIZE]; SIZE], task: usize, taken: &mut [bool; SIZE]) -> i64 {
    if task == SIZE {
        return 0;
    }

    let mut cheapest = i64::MAX;

    for agent in 0..SIZE {
        if !taken[agent] {
            taken[agent] = true;
            cheapest =
                cheapest.min(costs[task][agent] + cheapest_completion(costs, task + 1, taken));
            taken[agent] = false;
        }
    }

    cheapest
}

/// How the samples of one sampler turned out over all seeds.
#[derive(Debug, Default)]
struct Tally {
    /// Samples that violate no constraint.
    feasible: u64,
    /// Feasible samples with the optimal cost.
    optimal: u64,
    /// The sum of the costs of the feasible samples.
    feasible_cost: i64,
}

impl Tally {
    /// Decodes one sample and counts it.
    fn record(&mut self, encoding: &Encoding<i64>, sample: &Sample<'_, i64>, optimum: i64) {
        let decoded = encoding.decode(sample.bits);

        if decoded.is_feasible() {
            self.feasible += 1;
            self.feasible_cost += decoded.cost;
            self.optimal += u64::from(decoded.cost == optimum);
        }
    }

    /// Prints one row of the comparison table.
    fn print(&self, name: &str) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "small counts and sums, printed with one decimal"
        )]
        let mean = self.feasible_cost as f64 / self.feasible.max(1) as f64;

        println!(
            "{name:<34} {:>4} / {SEEDS}   {:>4} / {SEEDS}   {mean:>9.1}",
            self.feasible, self.optimal
        );
    }
}

/// Runs one sampler per seed to the end and tallies the decoded samples.
fn tally<S>(encoding: &Encoding<i64>, optimum: i64, sampler: impl Fn(u64) -> S) -> Tally
where
    S: for<'a> Sampler<Qubo<i64>, Sample<'a> = Sample<'a, i64>>,
    S::Error: core::fmt::Debug,
{
    let qubo = encoding.problem().qubo();
    let mut tally = Tally::default();

    for seed in 0..SEEDS {
        let mut sampler = sampler(seed);
        let run = sampler.sample(qubo, Unlimited).expect("a valid model");

        tally.record(encoding, &run.sample, optimum);
    }

    tally
}

/// Returns the exactly-one group of each task: its variable for each agent, in agent order.
///
/// Position `a` of every group is agent `a`, so two tasks may exchange their agents.
fn task_groups(encoding: &Encoding<i64>) -> Groups {
    let mut groups = Groups::new().with_exchange(true);

    for task in 0..encoding.tasks() {
        let row: [usize; SIZE] =
            core::array::from_fn(|agent| encoding.variable(task, agent).index());
        groups.push(&row);
    }

    groups
}

/// Prints the comparison of the samplers at the same number of proposals.
fn compare(encoding: &Encoding<i64>, optimum: i64) {
    let proposals = u64::from(ANNEALING_SWEEPS) * (SIZE * SIZE) as u64;
    let groups = task_groups(encoding);

    println!("{SEEDS} seeds, {proposals} proposals per run");
    println!(
        "{:<34} {:>10}   {:>10}   {:>9}",
        "sampler", "feasible", "optimal", "mean cost"
    );

    tally(encoding, optimum, |seed| {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        SimulatedAnnealing::<_, i64>::new(rng, Schedule::from_model(ANNEALING_SWEEPS))
    })
    .print("planning-qubo SimulatedAnnealing");

    tally(encoding, optimum, |seed| {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        Annealing::<_, i64>::new(rng, Settings::from_model(ANNEALING_SWEEPS))
    })
    .print("qubo::Annealing");

    tally(encoding, optimum, |seed| {
        Tempering::<_, i64, REPLICAS>::seeded(seed, Settings::from_model(TEMPERING_SWEEPS))
    })
    .print("qubo::Tempering (8 replicas)");

    tally(encoding, optimum, |seed| {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        Annealing::<_, i64>::new(rng, Settings::from_model(ANNEALING_SWEEPS))
            .with_groups(groups.clone())
    })
    .print("qubo::Annealing + group moves");

    tally(encoding, optimum, |seed| {
        Tempering::<_, i64, REPLICAS>::seeded(seed, Settings::from_model(TEMPERING_SWEEPS))
            .with_groups(groups.clone())
    })
    .print("qubo::Tempering + group moves");
}

/// Runs one tempering sample in frames of [`FRAME`] proposals and prints the plan.
fn run_in_frames(
    encoding: &Encoding<i64>,
    optimum: i64,
) -> Result<(), temper_san::qubo::SampleError> {
    let qubo = encoding.problem().qubo();
    let settings = Settings::from_model(TEMPERING_SWEEPS);
    let mut sampler = Tempering::<_, i64, REPLICAS>::seeded(1, settings);

    let mut frames = 1;
    let mut status = sampler.sample(qubo, Budget::Steps(FRAME))?.status;

    while status == Status::OutOfBudget {
        status = sampler.resume(Budget::Steps(FRAME))?.status;
        frames += 1;
    }

    let run = sampler.resume(Unlimited)?;
    let decoded = encoding.decode(run.sample.bits);

    println!("\none run in {frames} frames of {FRAME} proposals:");
    println!("  agent of each task: {:?}", decoded.agents);
    println!(
        "  cost {} (optimum {optimum}), violations: {:?}",
        decoded.cost, decoded.violations
    );

    Ok(())
}

/// Encodes the problem with `penalty`, compares the samplers and returns the encoding.
fn study(
    costs: &[[i64; SIZE]; SIZE],
    penalty: i64,
    optimum: i64,
) -> Result<Encoding<i64>, assignment::ShapeMismatch> {
    let encoding = assignment::encode(costs, &[1; SIZE], penalty)?;

    println!("\npenalty {penalty}");
    compare(&encoding, optimum);

    Ok(encoding)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let costs = costs();
    let optimum = optimum(&costs);

    println!(
        "{SIZE} tasks, {SIZE} agents, {} variables, optimal cost {optimum}",
        SIZE * SIZE
    );

    // A penalty above the sum of all costs makes every ground state a feasible optimum by
    // construction. It also puts a wall of that height between any two feasible
    // assignments, which no sampler that flips one bit at a time gets over once it is
    // cold enough to tell the costs apart. Group moves go around the wall.
    let safe = costs.iter().flatten().sum::<i64>() + 1;
    study(&costs, safe, optimum)?;

    // A penalty just above the largest single cost still makes breaking a constraint a
    // loss, and leaves walls that can be crossed.
    let tight = costs.iter().flatten().max().copied().unwrap_or(0) + 1;
    let encoding = study(&costs, tight, optimum)?;

    run_in_frames(&encoding, optimum)?;

    Ok(())
}
