//! Prints the refinement study of the manufactured heat problem.
//!
//! ```sh
//! cargo run --release -p fem-validation --features std --bin heat_tri
//! cargo run --release -p fem-validation --features std --bin heat_tri -- --csv > heat_tri.csv
//! ```

use fem_validation::Path;
use fem_validation::heat::{Row, observed_rate, study};
use temper_fem_core::Error;

/// Grid intervals per side of the meshes in the study.
const LEVELS: [usize; 6] = [4, 8, 16, 32, 64, 128];

/// Runs the study for both operator paths and prints it as a table, or as CSV when the
/// first argument is `--csv`.
fn main() -> Result<(), Error> {
    let csv = std::env::args()
        .nth(1)
        .is_some_and(|argument| argument == "--csv");

    if csv {
        println!(
            "path,intervals,h,nodes,l2_error,l2_rate,gradient_error,gradient_rate,iterations,relative_residual"
        );
    }

    for path in Path::ALL {
        let rows = study(&LEVELS, path)?;

        if csv {
            print_csv(path, &rows);
        } else {
            print_table(path, &rows);
        }
    }

    Ok(())
}

/// Returns the observed convergence rates of row `index` against the row before it, or
/// `None` for the first row.
fn rates(rows: &[Row], index: usize) -> Option<(f64, f64)> {
    let fine = rows[index];
    let coarse = rows[index.checked_sub(1)?];

    Some((
        observed_rate((coarse.h, coarse.l2_error), (fine.h, fine.l2_error)),
        observed_rate(
            (coarse.h, coarse.gradient_error),
            (fine.h, fine.gradient_error),
        ),
    ))
}

/// Prints the rows of one path as an aligned table.
fn print_table(path: Path, rows: &[Row]) {
    println!("\nheat_tri, {} operator", path.name());
    println!(
        "{:>5} {:>8} {:>12} {:>6} {:>12} {:>6} {:>6}",
        "n", "nodes", "L2 error", "rate", "grad error", "rate", "iter"
    );

    for (index, row) in rows.iter().enumerate() {
        let (l2_rate, gradient_rate) = rates(rows, index)
            .map_or(("-".into(), "-".into()), |(a, b)| {
                (format!("{a:.2}"), format!("{b:.2}"))
            });

        println!(
            "{:>5} {:>8} {:>12.4e} {:>6} {:>12.4e} {:>6} {:>6}",
            row.intervals,
            row.nodes,
            row.l2_error,
            l2_rate,
            row.gradient_error,
            gradient_rate,
            row.iterations
        );
    }
}

/// Prints the rows of one path as CSV records.
fn print_csv(path: Path, rows: &[Row]) {
    for (index, row) in rows.iter().enumerate() {
        let (l2_rate, gradient_rate) = rates(rows, index)
            .map_or((String::new(), String::new()), |(a, b)| {
                (format!("{a:.4}"), format!("{b:.4}"))
            });

        println!(
            "{},{},{},{},{:e},{},{:e},{},{},{:e}",
            path.name(),
            row.intervals,
            row.h,
            row.nodes,
            row.l2_error,
            l2_rate,
            row.gradient_error,
            gradient_rate,
            row.iterations,
            row.relative_residual
        );
    }
}
