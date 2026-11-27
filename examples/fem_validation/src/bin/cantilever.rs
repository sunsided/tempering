//! Prints the refinement study of the cantilever beam.
//!
//! ```sh
//! cargo run --release -p fem-validation --features std --bin cantilever
//! cargo run --release -p fem-validation --features std --bin cantilever -- --csv > cantilever.csv
//! ```

use fem_validation::Path;
use fem_validation::cantilever::{Beam, row};
use temper_fem_core::Error;

/// Grid squares through the height of the meshes in the study.
const LEVELS: [usize; 5] = [2, 4, 8, 16, 32];

/// Runs the study with the assembled operator and prints it as a table, or as CSV when the
/// first argument is `--csv`.
fn main() -> Result<(), Error> {
    let csv = std::env::args()
        .nth(1)
        .is_some_and(|argument| argument == "--csv");
    let beam = Beam::SLENDER;

    if csv {
        println!(
            "ny,nx,dofs,tip_deflection,euler_bernoulli,timoshenko,ratio_to_timoshenko,iterations"
        );
    } else {
        println!(
            "cantilever, L = {}, H = {}, plane stress",
            beam.length, beam.height
        );
        println!(
            "Euler-Bernoulli {:.6}, Timoshenko {:.6}",
            beam.euler_bernoulli(),
            beam.timoshenko()
        );
        println!(
            "{:>4} {:>5} {:>8} {:>12} {:>8} {:>7}",
            "ny", "nx", "dofs", "deflection", "ratio", "iter"
        );
    }

    for ny in LEVELS {
        let row = row(&beam, ny, Path::Assembled)?;

        if csv {
            println!(
                "{},{},{},{},{},{},{},{}",
                row.ny,
                row.nx,
                row.dofs,
                row.tip_deflection,
                beam.euler_bernoulli(),
                beam.timoshenko(),
                row.ratio,
                row.iterations
            );
        } else {
            println!(
                "{:>4} {:>5} {:>8} {:>12.6} {:>8.4} {:>7}",
                row.ny, row.nx, row.dofs, row.tip_deflection, row.ratio, row.iterations
            );
        }
    }

    Ok(())
}
