//! Compares three ways of evaluating a proposal on the same annealing run.
//!
//! ```text
//! cargo bench -p rectangle-packing
//! ```
//!
//! 1. **full copy, full evaluation**: clone the layout, change the clone, recompute its
//!    energy from scratch, keep the clone if accepted. What a "return a new candidate
//!    state" API forces.
//! 2. **in place, full evaluation**: change the layout in place, recompute its energy from
//!    scratch, undo if rejected. Driven by the [`Annealer`] through
//!    [`TransactionalProblem`], see [`ApplyFirst`].
//! 3. **in place, delta evaluation**: the [`Annealer`] with
//!    [`evaluate`](ReversibleProblem::evaluate).
//!
//! All three use the same seed, kernel, schedule and acceptance rule. Because the energies
//! are exact integers they take the *same* path and must end with the same energy, which the
//! benchmark asserts. Only the cost per proposal differs.
//!
//! No benchmarking framework is used: one proposal costs between 0.2 and 10 microseconds and
//! a run executes hundreds of thousands of them, so a wall-clock average is stable enough,
//! and the example stays free of heavy dependencies.
//!
//! Without `--bench` on the command line (as under `cargo test --all-targets`) a short smoke
//! run checks that the three strategies agree and skips nothing else.

use std::alloc::System;
use std::time::Instant;

use rand_core::Rng;
use rectangle_packing::{Atlas, FULL_EVALUATION_TERMS, Move, Mover, SplitMix64, Undo, cooling};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use temper_san::{
    Annealer, Budget, Evaluation, Geometric, Proposal, ReversibleProblem, Schedule, Symmetric,
    TransactionalProblem, decide, log_acceptance,
};

/// The process allocator, counting the bytes each strategy requests.
#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Seed of the benchmark run.
const SEED: u64 = 2026;

/// Number of proposals per strategy when benchmarking.
const BENCH_STEPS: u64 = 300_000;

/// Number of proposals per strategy in the smoke run.
const SMOKE_STEPS: u64 = 3_000;

/// What one strategy did and what it cost.
struct Measurement {
    /// Short name of the strategy.
    name: &'static str,
    /// Number of proposals processed.
    proposals: u64,
    /// Number of accepted proposals.
    accepted: u64,
    /// Energy of the final layout, from the oracle.
    energy: f64,
    /// Energy terms evaluated over the whole run.
    terms: u64,
    /// Wall-clock duration of the run in seconds.
    seconds: f64,
    /// Bytes requested from the allocator during the run.
    bytes: usize,
}

fn main() {
    let benchmarking = std::env::args().any(|argument| argument == "--bench");
    let steps = if benchmarking {
        BENCH_STEPS
    } else {
        SMOKE_STEPS
    };

    let measurements = [
        measure("full copy + full evaluation", steps, full_copy),
        measure("in place + full evaluation", steps, in_place_full),
        measure("in place + delta evaluation", steps, in_place_delta),
    ];

    for measurement in &measurements {
        assert_eq!(
            measurement.energy.to_bits(),
            measurements[0].energy.to_bits(),
            "{} left the common path",
            measurement.name
        );
    }

    if benchmarking {
        report(&measurements);
    }
}

/// The result of running one strategy: accepted proposals and energy terms evaluated.
struct Tally {
    /// Number of accepted proposals.
    accepted: u64,
    /// Energy terms evaluated over the whole run.
    terms: u64,
}

/// Runs `strategy` on a fresh instance and measures time and allocation.
fn measure(
    name: &'static str,
    steps: u64,
    strategy: fn(&mut Atlas, &mut SplitMix64, u64) -> Tally,
) -> Measurement {
    let mut rng = SplitMix64::new(SEED);
    let mut atlas = Atlas::scattered(&mut rng);

    let region = Region::new(GLOBAL);
    let started = Instant::now();
    let tally = strategy(&mut atlas, &mut rng, steps);
    let seconds = started.elapsed().as_secs_f64();
    let bytes = region.change().bytes_allocated;

    Measurement {
        name,
        proposals: steps,
        accepted: tally.accepted,
        energy: ReversibleProblem::energy(&atlas),
        terms: tally.terms,
        seconds,
        bytes,
    }
}

/// Strategy 1: every proposal clones the layout and evaluates the clone from scratch.
///
/// Written by hand on top of [`log_acceptance`] and [`decide`], because copying the state
/// is exactly what the annealer is built to avoid.
fn full_copy(atlas: &mut Atlas, rng: &mut SplitMix64, steps: u64) -> Tally {
    let schedule = cooling(steps).expect("a positive step count");
    let mut energy = ReversibleProblem::energy(atlas);
    let mut accepted = 0;

    for step in 0..steps {
        let mv = Mover.propose(atlas, rng);

        // The atlas keeps no running total and ignores the delta argument, so the copy can be
        // changed without evaluating the move first, which is the point of this strategy.
        let mut candidate = atlas.clone();
        let _undo = candidate.apply(&mv, 0.0);
        let delta = ReversibleProblem::energy(&candidate) - energy;

        if accepts(&schedule, step, delta, rng) {
            *atlas = candidate;
            energy += delta;
            accepted += 1;
        }
    }

    Tally {
        accepted,
        terms: steps * FULL_EVALUATION_TERMS,
    }
}

/// The layout as a problem that must make a move before it can score it.
///
/// `begin` applies the move and recomputes the whole energy; the delta is the difference to
/// the running total, which `commit` then updates from the delta the annealer hands back.
struct ApplyFirst<'a> {
    /// The layout being annealed.
    atlas: &'a mut Atlas,
    /// Energy of the layout as of the last committed move.
    energy: f64,
}

impl TransactionalProblem for ApplyFirst<'_> {
    type Move = Move;
    type Trial = Undo;
    type Energy = f64;

    fn energy(&self) -> f64 {
        ReversibleProblem::energy(self.atlas)
    }

    fn begin(&mut self, mv: &Move) -> (Undo, Evaluation<f64>) {
        // The delta is not known yet; the atlas ignores the argument.
        let undo = self.atlas.apply(mv, 0.0);
        let delta = ReversibleProblem::energy(self.atlas) - self.energy;

        (undo, Evaluation::with_work(delta, FULL_EVALUATION_TERMS))
    }

    fn commit(&mut self, _mv: &Move, _trial: Undo, delta: f64) {
        // `begin` already made the move, so the undo data is simply dropped.
        self.energy += delta;
    }

    fn rollback(&mut self, trial: Undo) {
        self.atlas.undo(trial);
    }
}

impl Proposal<ApplyFirst<'_>> for Mover {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &ApplyFirst<'_>, rng: &mut R) -> Move {
        Proposal::<Atlas>::propose(self, problem.atlas, rng)
    }
}

/// Strategy 2: every proposal is applied in place, evaluated from scratch and undone if
/// rejected, driven by the annealer.
fn in_place_full(atlas: &mut Atlas, rng: &mut SplitMix64, steps: u64) -> Tally {
    let energy = ReversibleProblem::energy(atlas);
    let mut problem = ApplyFirst { atlas, energy };

    anneal(&mut problem, rng, steps)
}

/// Strategy 3: the annealer, which asks for the delta and applies accepted moves only.
fn in_place_delta(atlas: &mut Atlas, rng: &mut SplitMix64, steps: u64) -> Tally {
    anneal(atlas, rng, steps)
}

/// Runs the annealer over `problem` for `steps` proposals and adds up the reported work.
fn anneal<P>(problem: &mut P, rng: &mut SplitMix64, steps: u64) -> Tally
where
    P: TransactionalProblem<Energy = f64>,
    Mover: Proposal<P>,
{
    let schedule = cooling(steps).expect("a positive step count");
    let mut annealer = Annealer::new(schedule, problem)
        .expect("a finite initial energy")
        .with_step_limit(steps);
    let mut proposal = Symmetric(Mover);
    let mut terms = 0;

    while !annealer.is_complete() {
        let mut budget = Budget::Steps(u32::MAX);
        let progress = annealer
            .advance(problem, &mut proposal, rng, &mut budget)
            .expect("finite energies and temperatures");
        terms += progress.spent.work_units;
    }

    Tally {
        accepted: annealer.state().stats.accepted,
        terms,
    }
}

/// Decides one proposal exactly as the annealer does, drawing the same random numbers.
fn accepts(schedule: &Geometric<f64>, step: u64, delta: f64, rng: &mut SplitMix64) -> bool {
    let temperature = schedule.temperature(step);
    let log_alpha =
        log_acceptance(delta, temperature, 0.0, 0.0).expect("finite energies and temperatures");

    decide(log_alpha, rng)
}

/// Prints one table row per strategy, with the cost relative to the first.
fn report(measurements: &[Measurement]) {
    let baseline = nanoseconds_per_proposal(&measurements[0]);

    println!(
        "{:<28} {:>12} {:>10} {:>15} {:>14} {:>14}",
        "strategy", "ns/proposal", "relative", "terms/proposal", "accepted/s", "bytes/proposal"
    );

    for measurement in measurements {
        let nanoseconds = nanoseconds_per_proposal(measurement);

        println!(
            "{:<28} {:>12.0} {:>9.1}% {:>15.1} {:>14.0} {:>14.1}",
            measurement.name,
            nanoseconds,
            100.0 * nanoseconds / baseline,
            ratio(measurement.terms, measurement.proposals),
            ratio(measurement.accepted, 1) / measurement.seconds,
            ratio(measurement.bytes as u64, measurement.proposals),
        );
    }
}

/// Returns the average wall-clock time of one proposal in nanoseconds.
fn nanoseconds_per_proposal(measurement: &Measurement) -> f64 {
    measurement.seconds * 1e9 / ratio(measurement.proposals, 1)
}

/// Returns `numerator / denominator` as a floating-point number.
fn ratio(numerator: u64, denominator: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "report figures do not need more than 53 bits"
    )]
    let quotient = numerator as f64 / denominator as f64;

    quotient
}
