//! Simulates the soft cantilever and prints its motion.
//!
//! ```sh
//! cargo run --release -p soft-body-tet --features std
//! cargo run --release -p soft-body-tet --features std -- --csv > soft_body.csv
//! ```

use femto::Error;
use soft_body_tet::{Cantilever, Model, Run, Settings};

/// Grid cubes through the thickness of the bar.
const REFINEMENT: usize = 2;

/// Sweeps over the elements the simulation may spend per call, to show a frame budget.
const SLICE: u64 = 40;

/// Runs the documented scenario and prints it as a table, or as CSV when the first
/// argument is `--csv`.
fn main() -> Result<(), Error> {
    let csv = std::env::args()
        .nth(1)
        .is_some_and(|argument| argument == "--csv");
    let bar = Cantilever::new(REFINEMENT, Model::stable_neo_hookean())?;
    let settings = Settings {
        slice: SLICE,
        ..Settings::FRAMES
    };
    let run = bar.simulate(&settings)?;

    if csv {
        print_csv(&run);
    } else {
        print_table(&bar, &settings, &run)?;
    }

    Ok(())
}

/// Prints every time step as a CSV row.
fn print_csv(run: &Run) {
    println!(
        "time,tip_deflection,elastic_energy,kinetic_energy,min_volume_ratio,newton_iterations"
    );

    for sample in &run.samples {
        println!(
            "{},{},{},{},{},{}",
            sample.time,
            sample.tip_deflection,
            sample.elastic_energy,
            sample.kinetic_energy,
            sample.min_volume_ratio,
            sample.newton_iterations
        );
    }
}

/// Prints every tenth time step and a summary of the run.
fn print_table(bar: &Cantilever, settings: &Settings, run: &Run) -> Result<(), Error> {
    println!(
        "soft cantilever, {} nodes, {} tetrahedra, {}, dt = {:.4} s",
        bar.block.nodes.len(),
        bar.block.cells.len(),
        bar.model.name(),
        settings.dt
    );
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>8} {:>6}",
        "time", "tip drop", "elastic", "kinetic", "min J", "newton"
    );

    for sample in run.samples.iter().skip(9).step_by(10) {
        println!(
            "{:>6.3} {:>10.5} {:>10.4} {:>10.4} {:>8.4} {:>6}",
            sample.time,
            sample.tip_deflection,
            sample.elastic_energy,
            sample.kinetic_energy,
            sample.min_volume_ratio,
            sample.newton_iterations
        );
    }

    let equilibrium = bar.tip_deflection(&bar.equilibrium()?);
    println!("static equilibrium tip drop: {equilibrium:.5} m");
    println!(
        "{} time steps took {} sweeps in {} calls of at most {} sweeps",
        settings.steps, run.sweeps, run.calls, settings.slice
    );

    Ok(())
}
