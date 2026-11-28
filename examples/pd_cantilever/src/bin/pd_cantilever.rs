//! Prints how projective dynamics converges to the Newton reference on a soft cantilever.

use std::time::Instant;

use pd_cantilever::Beam;

/// Runs the convergence table and a budgeted run.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let beam = Beam::new(5, 0.2, 1000.0, 2e6);
    let reference = beam.reference_deflection()?;

    println!(
        "beam 1.0 x 0.2 x 0.2 m, {} tetrahedra, E = 2 MPa, rho = 1000 kg/m^3",
        beam.tetrahedra()
    );
    println!(
        "Newton reference (`femto::dynamics`, corotational, nu = 0): tip deflection {reference:.6} m"
    );
    println!();
    println!("iterations  at 0.25 s     after 5 s     error vs Newton  top speed  us/frame");

    for iterations in [2, 5, 10, 20, 40] {
        let start = Instant::now();
        let run = beam.settle(iterations, 300, 2.0, None)?;
        let per_frame = start.elapsed().as_secs_f64() * 1e6 / f64::from(run.frames);

        println!(
            "{iterations:>10}  {:>8.5} m  {:>10.6} m  {:>13.3} %  {:>9.2e}  {per_frame:>8.1}",
            run.early,
            run.deflection,
            100.0 * (run.deflection - reference) / reference,
            run.top_speed
        );
    }

    let full = beam.settle(20, 300, 2.0, None)?;
    let budget = full.max_work / 4;
    let capped = beam.settle(20, 300, 2.0, Some(budget))?;

    println!();
    println!(
        "budget {budget} work units per frame (a quarter of {}): {} iterations per frame, deflection {:.6} m",
        full.max_work, capped.min_iterations, capped.deflection
    );

    Ok(())
}
