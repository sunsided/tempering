//! Packs the benchmark atlas and prints the result.
//!
//! ```text
//! cargo run --release -p rectangle-packing --features std --bin pack -- [SEED] [STEPS]
//! ```
//!
//! The run is cut into slices of [`SLICE`] proposals, the way a game would spend a fixed
//! budget per frame. In debug builds the energy the annealer tracked from deltas is compared
//! with a full recomputation after every slice.

use std::process::ExitCode;
use std::time::Instant;

use rectangle_packing::{ATLAS, Atlas, Mover, Placement, RECTS, SplitMix64, Terms, cooling};
use temper_san::{
    Annealer, Budget, Checkpoint, Error, Geometric, ReversibleProblem, StopReason, Symmetric,
};

/// Seed used when none is given; the one the documented outcome was recorded with.
const DEFAULT_SEED: u64 = 2026;

/// Number of proposals used when none is given.
const DEFAULT_STEPS: u64 = 2_000_000;

/// Number of proposals per budget slice.
const SLICE: u32 = 4_096;

/// The annealer type this binary drives.
type Run = Annealer<Atlas, Geometric<f64>, Checkpoint<[Placement; RECTS]>>;

fn main() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    let seed = parse_or(arguments.next(), DEFAULT_SEED);
    let steps = parse_or(arguments.next(), DEFAULT_STEPS).max(1);

    match pack(seed, steps) {
        Ok(terms) if terms.is_valid() => ExitCode::SUCCESS,
        Ok(_) => {
            eprintln!("the layout still violates a constraint; give it more steps");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("annealing failed: {error:?}");
            ExitCode::FAILURE
        }
    }
}

/// Parses an optional command line argument, falling back to `default` if absent or invalid.
fn parse_or(argument: Option<String>, default: u64) -> u64 {
    argument
        .and_then(|text| text.parse().ok())
        .unwrap_or(default)
}

/// Anneals the instance for `seed` over `steps` proposals, prints a report and returns the
/// terms of the best layout.
fn pack(seed: u64, steps: u64) -> Result<Terms, Error> {
    let mut rng = SplitMix64::new(seed);
    let mut atlas = Atlas::scattered(&mut rng);
    let initial = atlas.terms();

    let mut annealer =
        Annealer::with_checkpoint(cooling(steps)?, &atlas, [Placement::default(); RECTS])?
            .with_step_limit(steps);

    let started = Instant::now();
    let work_units = run_in_slices(&mut annealer, &mut atlas, &mut rng)?;
    let elapsed = started.elapsed();

    annealer.restore_best(&mut atlas);
    let best = atlas.terms();

    println!("seed {seed}, {steps} proposals in {elapsed:.2?}");
    print_terms("initial", &initial);
    print_terms("best", &best);
    print_run(&annealer, &atlas, work_units, elapsed.as_secs_f64());
    print_map(&atlas);

    Ok(best)
}

/// Advances the run slice by slice until the step limit and returns the work units spent.
fn run_in_slices(
    annealer: &mut Run,
    atlas: &mut Atlas,
    rng: &mut SplitMix64,
) -> Result<u64, Error> {
    let mut proposal = Symmetric(Mover);
    let mut work_units = 0;

    loop {
        let mut slice = Budget::Steps(SLICE);
        let progress = annealer.advance(atlas, &mut proposal, rng, &mut slice)?;
        work_units += progress.spent.work_units;

        debug_assert!(
            annealer.state().energy.to_bits() == atlas.energy().to_bits(),
            "the energy tracked from deltas left the full recomputation"
        );

        if progress.stop == StopReason::Completed {
            return Ok(work_units);
        }
    }
}

/// Prints one line with the energy terms of a layout.
fn print_terms(label: &str, terms: &Terms) {
    println!(
        "{label:>8}: energy {:>12}  overlap {:>8}  overflow {:>8}  bounding area {:>8}",
        terms.energy(),
        terms.overlap,
        terms.overflow,
        terms.bounding_area
    );
}

/// Prints acceptance, fill and throughput figures of a finished run.
fn print_run(annealer: &Run, atlas: &Atlas, work_units: u64, seconds: f64) {
    let run = annealer.state();
    let stats = run.stats;
    let proposals = stats.proposals().max(1);
    let terms = atlas.terms();

    println!(
        "accepted {} of {} ({} uphill), best found at step {}",
        stats.accepted,
        stats.proposals(),
        stats.uphill,
        run.best_step
    );
    println!(
        "fill {:.1} % of the bounding box, {:.1} % of the atlas in use",
        percent(atlas.total_area(), terms.bounding_area),
        percent(terms.bounding_area, u64::from(ATLAS) * u64::from(ATLAS))
    );
    println!(
        "{:.0} ns/proposal, {:.1} energy terms/proposal",
        seconds * 1e9 / ratio(proposals, 1),
        ratio(work_units, proposals)
    );
}

/// Returns `part / whole` in percent.
fn percent(part: u64, whole: u64) -> f64 {
    100.0 * ratio(part, whole.max(1))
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

/// Number of character columns of the printed map.
const MAP_COLUMNS: u32 = 64;

/// Number of character rows of the printed map; half the columns, as glyphs are tall.
const MAP_ROWS: u32 = 32;

/// Prints a coarse picture of the atlas, one glyph per rectangle.
///
/// Each character samples the pixel at its center: `.` is free, a glyph is the rectangle
/// covering it and `#` marks a pixel that two rectangles claim.
fn print_map(atlas: &Atlas) {
    for row in 0..MAP_ROWS {
        let y = (2 * row + 1) * ATLAS / (2 * MAP_ROWS);
        let line: String = (0..MAP_COLUMNS)
            .map(|column| glyph_at(atlas, (2 * column + 1) * ATLAS / (2 * MAP_COLUMNS), y))
            .collect();

        println!("{line}");
    }
}

/// The glyphs of the 64 rectangles, by index.
const GLYPHS: &[u8; RECTS] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+*";

/// Returns the map glyph for the pixel at `(x, y)`.
fn glyph_at(atlas: &Atlas, x: u32, y: u32) -> char {
    let mut covering = (0..RECTS).filter(|&rect| {
        let footprint = atlas.footprint(rect);

        (footprint.left..footprint.right).contains(&x)
            && (footprint.top..footprint.bottom).contains(&y)
    });

    match (covering.next(), covering.next()) {
        (None, _) => '.',
        (Some(rect), None) => char::from(GLYPHS[rect]),
        (Some(_), Some(_)) => '#',
    }
}
