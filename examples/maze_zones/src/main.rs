//! Generates a maze with `amaze`, places the zones of a level on it with simulated
//! annealing and with tabu search, and prints the map.
//!
//! Usage: `maze_zones [seed]`.

#![forbid(unsafe_code)]

use amaze::generators::RecursiveBacktracker4;
use maze_zones::{Direction, Maze, Places, Report, Role, ZONES, ZoneMove, Zones, from_amaze};
use tempering::methods::TabuSearch;
use tempering::moves::{Mix, Swaps};
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{Annealer, Budget, Error, Geometric, Symmetric};

/// Columns of the maze.
const WIDTH: usize = 12;

/// Cells of the maze.
const CELLS: usize = WIDTH * WIDTH;

/// Proposals of the annealing run.
const STEPS: u32 = 40_000;

/// Generates the maze, solves the placement twice and prints the results.
fn main() -> Result<(), Error> {
    let seed = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(1_u64);
    let grid = RecursiveBacktracker4::new_from_seed(seed).generate(WIDTH, WIDTH);
    let maze = Box::new(from_amaze::<CELLS>(&grid)?);

    let annealed = anneal(&maze, seed)?;
    let searched = tabu(&maze, seed)?;

    println!("{}", render(&annealed));
    print_report("simulated annealing", &annealed.report());
    print_report("tabu search", &searched.report());

    Ok(())
}

/// Places the zones by simulated annealing and returns the best placement.
fn anneal(maze: &Maze<CELLS>, seed: u64) -> Result<Zones<'_, CELLS>, Error> {
    let mut zones = Zones::new(maze);
    let mut proposal = Symmetric(Mix::new((Places, Swaps), [3, 1])?);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let schedule = Geometric::between(40.0, 0.2, u64::from(STEPS))?;
    let mut annealer =
        Annealer::with_checkpoint(schedule, &zones, [0; ZONES])?.with_step_limit(u64::from(STEPS));

    annealer.advance(
        &mut zones,
        &mut proposal,
        &mut rng,
        &mut Budget::Steps(STEPS),
    )?;
    annealer.restore_best(&mut zones);

    Ok(zones)
}

/// Places the zones by tabu search over the same moves and returns the final placement.
fn tabu(maze: &Maze<CELLS>, seed: u64) -> Result<Zones<'_, CELLS>, Error> {
    let mut zones = Zones::new(maze);
    let mut proposal = Mix::new((Places, Swaps), [3, 1])?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut search = TabuSearch::<_, _, 6>::new(40, |mv: &ZoneMove| mv.zones(), &zones)?
        .with_iteration_limit(1_000);

    search.advance(
        &mut zones,
        &mut proposal,
        &mut rng,
        &mut Budget::Steps(STEPS),
    )?;

    Ok(zones)
}

/// Draws the maze with the zone letters in their cells.
fn render(zones: &Zones<'_, CELLS>) -> String {
    let maze = zones.maze();
    let mut out = String::from("+");
    out.push_str(&"---+".repeat(maze.width()));
    out.push('\n');

    for row in 0..maze.height() {
        let cells = (row * maze.width())..((row + 1) * maze.width());
        let mut middle = String::from("|");
        let mut bottom = String::from("+");

        for cell in cells {
            let letter = zones
                .zone_at(cell)
                .map_or(' ', |zone| Role::of(zone).letter());
            middle.push(' ');
            middle.push(letter);
            middle.push(' ');
            middle.push(if maze.is_open(cell, Direction::East) {
                ' '
            } else {
                '|'
            });
            bottom.push_str(if maze.is_open(cell, Direction::South) {
                "   +"
            } else {
                "---+"
            });
        }

        out.push_str(&middle);
        out.push('\n');
        out.push_str(&bottom);
        out.push('\n');
    }

    out
}

/// Prints the terms of the objective of one solver.
fn print_report(solver: &str, report: &Report) {
    println!(
        "{solver:>20}: energy {:7.1}, main path {:2}, key detour {:2}, treasure spread {:2}, \
         guard distance {:2}, hard violations {}, soft violations {}",
        report.energy(),
        report.main_path,
        report.key_detour,
        report.treasure_spread,
        report.guard_distance,
        report.hard_violations,
        report.soft_violations,
    );
}
