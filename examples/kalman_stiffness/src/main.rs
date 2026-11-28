//! Prints how the filter follows the degrading tip region, every 20 load cycles.

#![forbid(unsafe_code)]

use kalman_stiffness::{Cantilever, Experiment, run};

fn main() -> Result<(), femto::Error> {
    let model = Cantilever::new()?;
    let experiment = Experiment::DEGRADING_TIP;
    let samples = run(&model, &experiment)?;

    println!(" step | E_root true  estimate  ±     | E_tip true  estimate  ±");

    for sample in samples
        .iter()
        .filter(|sample| sample.step % 20 == 0 || sample.step == 1)
    {
        println!(
            " {:>4} | {:>9.1} {:>9.1} {:>5.1} % | {:>9.1} {:>9.1} {:>5.1} %",
            sample.step,
            sample.truth[0],
            sample.estimate[0],
            100.0 * sample.spread[0],
            sample.truth[1],
            sample.estimate[1],
            100.0 * sample.spread[1],
        );
    }

    Ok(())
}
