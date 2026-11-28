//! Positions the squad by simulated annealing in frame-sized slices, compares with basin
//! hopping, and prints the map.
//!
//! Usage: `tactical_formation [seed]`.

#![forbid(unsafe_code)]

use tactical_formation::{Battlefield, Formation, HEIGHT, LAYOUT, Report, UNITS, Unit, WIDTH};
use tempering::methods::BasinHopping;
use tempering::methods::basin::Settings;
use tempering::moves::{Kernel, Mix, Nudges, Step, Swaps};
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{Annealer, Budget, Error, Geometric, StopReason, Symmetric};

/// Proposals of the annealing run.
const STEPS: u64 = 60_000;

/// Work units one frame may spend on the formation.
const FRAME: u64 = 1_500;

/// Initial temperature; also the reference of the cooled step size.
const HOT: f64 = 20.0;

/// Upper map bound for the reflection, just inside the last tile.
const EDGE: f64 = 23.999;

/// Solves the formation twice and prints the results.
fn main() -> Result<(), Error> {
    let seed = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(1_u64);
    let field = Battlefield::new();

    let (annealed, frames) = anneal(&field, seed)?;
    let hopped = hop(&field, seed)?;

    println!("{}", render(&annealed));
    println!("simulated annealing, {frames} frames of {FRAME} work units:");
    print_report(&annealed);
    println!("basin hopping:");
    print_report(&hopped);

    Ok(())
}

/// Anneals the formation one frame budget at a time; returns it and the frame count.
fn anneal(field: &Battlefield, seed: u64) -> Result<(Formation<'_>, u32), Error> {
    let mut formation = Formation::new(field);
    let step = Step::new(Kernel::Gaussian, 3.0)?.cooled(HOT, 0.5)?;
    let mut proposal = Symmetric(Mix::new(
        (Nudges::new(step).within(0.0, EDGE)?, Swaps),
        [9, 1],
    )?);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let schedule = Geometric::between(HOT, 0.05, STEPS)?;
    let mut annealer =
        Annealer::with_checkpoint(schedule, &formation, [[0.0; 2]; UNITS])?.with_step_limit(STEPS);
    let mut frames = 0;

    loop {
        frames += 1;
        let progress = annealer.advance(
            &mut formation,
            &mut proposal,
            &mut rng,
            &mut Budget::WorkUnits(FRAME),
        )?;

        if progress.stop == StopReason::Completed {
            break;
        }
    }

    annealer.restore_best(&mut formation);

    Ok((formation, frames))
}

/// Positions the formation by basin hopping: large kicks, small descents.
fn hop(field: &Battlefield, seed: u64) -> Result<Formation<'_>, Error> {
    let mut formation = Formation::new(field);
    let mut kick = Mix::new(
        (
            Nudges::new(Step::new(Kernel::Cauchy, 4.0)?).within(0.0, EDGE)?,
            Swaps,
        ),
        [3, 1],
    )?;
    let mut local = Nudges::new(Step::new(Kernel::Gaussian, 0.4)?).within(0.0, EDGE)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let settings = Settings {
        temperature: 2.0,
        kicks: 3,
        patience: 200,
        max_descent: 2_000,
    };
    let mut hopping = BasinHopping::with_tracker(
        settings,
        &formation,
        [[0.0; 2]; UNITS],
        tempering::Checkpoint::new([[0.0; 2]; UNITS]),
    )?;

    let budget = u32::try_from(STEPS).expect("the step count fits u32");
    hopping.advance(
        &mut formation,
        &mut kick,
        &mut local,
        &mut rng,
        &mut Budget::Steps(budget),
    )?;
    tempering::Snapshot::restore_from(&mut formation, hopping.best().snapshot());

    Ok(formation)
}

/// Draws the map with walls, enemies and the units.
fn render(formation: &Formation<'_>) -> String {
    let mut rows: Vec<Vec<char>> = LAYOUT
        .iter()
        .map(|row| {
            row.chars()
                .map(|tile| if tile == '.' { ' ' } else { tile })
                .collect()
        })
        .collect();

    for (unit, &position) in formation.positions().iter().enumerate() {
        let tile = Battlefield::tile(position);
        rows[tile / WIDTH][tile % WIDTH] = Unit::of(unit).letter();
    }

    let border = format!("+{}+", "-".repeat(WIDTH));
    let body: Vec<String> = rows
        .iter()
        .map(|row| format!("|{}|", row.iter().collect::<String>()))
        .collect();
    debug_assert_eq!(body.len(), HEIGHT);

    format!("{border}\n{}\n{border}", body.join("\n"))
}

/// Prints the energy and the terms of the objective.
fn print_report(formation: &Formation<'_>) {
    let report: Report = formation.report();

    println!(
        "  energy {:6.1}: exposure {:5.1}, blind shooters {}, crowded pairs {}, spread {:4.1} tiles, \
         medic {:3.1} tiles off centre, in walls {}",
        tempering::ReversibleProblem::energy(formation),
        report.exposure,
        report.blind_shooters,
        report.crowded_pairs,
        report.spread,
        report.medic_offset,
        report.in_walls,
    );
}
