//! Command-line demo: anneal one dungeon and print what happened.
//!
//! ```text
//! cargo run --release -p dungeon-incremental --features std [-- SEED [STEPS]]
//! ```

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use dungeon_incremental::{
    Breakdown, CORRIDORS, Dungeon, Map, Outcome, ROOMS, Settings, SplitMix64, anneal,
};

/// Seed used when none is given on the command line; also the golden seed of the tests.
const DEFAULT_SEED: u64 = 7;

/// Energy terms a full evaluation visits: all pairs, all corridors, all boundary terms.
const FULL_TERMS: usize = ROOMS * (ROOMS - 1) / 2 + CORRIDORS + ROOMS;

/// Runs the demo and reports whether the final layout is valid.
fn main() -> ExitCode {
    let seed = argument(1).unwrap_or(DEFAULT_SEED);
    let mut settings = Settings::default();
    settings.steps = argument(2).unwrap_or(settings.steps);

    let mut rng = SplitMix64::new(seed);
    let mut dungeon = Dungeon::generate(&mut rng);
    println!("seed {seed}, initial layout:\n{}", Map(&dungeon));

    let started = Instant::now();
    let outcome = match anneal(&mut dungeon, &mut rng, &settings) {
        Ok(outcome) => outcome,
        Err(error) => {
            eprintln!("annealing failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let seconds = started.elapsed().as_secs_f64();

    println!("best layout:\n{}", Map(&dungeon));
    print_outcome(&outcome, seconds);

    if outcome.best.is_valid() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Parses the command-line argument at `position` as a number, if present and well formed.
fn argument(position: usize) -> Option<u64> {
    env::args().nth(position)?.parse().ok()
}

/// Prints the before/after energy terms and the cost of the run.
fn print_outcome(outcome: &Outcome, seconds: f64) {
    print_breakdown("initial", &outcome.initial);
    print_breakdown("best", &outcome.best);

    let stats = &outcome.stats;
    let terms = ratio(outcome.terms_visited, outcome.steps);
    println!(
        "{} proposals, {} accepted ({} uphill), best after {}",
        outcome.steps, stats.accepted, stats.uphill, outcome.best_step,
    );
    println!("{terms:.1} energy terms per proposal; a full evaluation visits {FULL_TERMS}");
    println!(
        "{:.0} ns per proposal, layout is {}",
        seconds * 1e9 / ratio(outcome.steps.max(1), 1),
        if outcome.best.is_valid() {
            "valid"
        } else {
            "INVALID"
        },
    );
}

/// Prints one line with the total energy and every term of `breakdown`.
fn print_breakdown(label: &str, breakdown: &Breakdown) {
    println!(
        "{label:>8}: energy {:>6} | overlap {:>5} | outside {:>4} | corridors {:>4} | \
         unreachable {:>2} | thematic {:>4}",
        breakdown.total(),
        breakdown.overlap_cells,
        breakdown.boundary_cells,
        breakdown.corridor_cells,
        breakdown.unreachable_rooms,
        breakdown.thematic,
    );
}

/// Divides two counters as floating-point numbers, for display only.
///
/// A zero denominator counts as one, so a run of zero proposals prints zeros, not `NaN`.
#[expect(
    clippy::cast_precision_loss,
    reason = "display of counters far below 2^53"
)]
fn ratio(numerator: u64, denominator: u64) -> f64 {
    numerator as f64 / denominator.max(1) as f64
}
