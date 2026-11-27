//! Prints what annealing alone and annealing followed by gradient refinement achieve on the
//! example's facility location problem, for a short and a long annealing budget.

use facility_refinement::solve::{self, Outcome, Settings};
use facility_refinement::{DEPOTS, MAP, Placement, sites};
use temper_san::rng::Xoshiro256PlusPlus;

/// Seed of the customer set.
const SITES: u64 = 7;

/// Seed of the annealing runs.
const RUN: u64 = 1;

/// Runs the comparison for two annealing budgets.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for steps in [1_000, 4_000, 40_000] {
        compare(&Settings {
            steps,
            ..Settings::default()
        })?;
    }

    Ok(())
}

/// Runs the hybrid, then annealing alone with the refinement's evaluations added as extra
/// proposals, and prints both.
fn compare(settings: &Settings) -> Result<(), Box<dyn std::error::Error>> {
    let customers = sites::customers(SITES);
    let start = [[0.5 * MAP; 2]; DEPOTS];

    let mut hybrid = Placement::new(customers, start);
    let outcome = solve::run(
        &mut hybrid,
        &mut Xoshiro256PlusPlus::seed_from_u64(RUN),
        settings,
    )?;

    let longer = Settings {
        steps: settings.steps + u64::from(outcome.evaluations),
        ..*settings
    };
    let mut alone = Placement::new(customers, start);
    let annealed_only = solve::anneal(
        &mut alone,
        &mut Xoshiro256PlusPlus::seed_from_u64(RUN),
        &longer,
    )?;

    report(settings, &outcome, longer.steps, annealed_only);
    println!("  depots after refinement: {:.3?}", hybrid.layout().depots);

    Ok(())
}

/// Prints one comparison.
fn report(settings: &Settings, outcome: &Outcome, longer: u64, annealed_only: f64) {
    println!("annealing budget {} proposals", settings.steps);
    println!("  start                       {:>12.4}", outcome.initial);
    println!("  annealed                    {:>12.4}", outcome.annealed);
    println!(
        "  + refined ({:>3} evaluations) {:>12.4}  (projected gradient {:.1e}, {} L-BFGS steps, {} reassigned, {:?})",
        outcome.evaluations,
        outcome.refined,
        outcome.gradient,
        outcome.iterations,
        outcome.reassigned,
        outcome.stop
    );
    println!("  annealing alone, {longer} proposals {annealed_only:>12.4}");
}
