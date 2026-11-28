//! The hybrid run: annealing followed by refinement.

use facility_refinement::solve::{self, Settings};
use facility_refinement::{DEPOTS, MAP, Placement, sites};
use tempering::ReversibleProblem;
use tempering::rng::Xoshiro256PlusPlus;
use tempering_core::StopReason;
use tempering_core::gradient::{Differentiable, Parameterized};

/// A short annealing run, where the positions are still rough.
fn short() -> Settings {
    Settings {
        steps: 1_000,
        ..Settings::default()
    }
}

/// Runs the hybrid on the example's customers from the centre of the map.
fn hybrid(settings: &Settings, run: u64) -> (Placement, solve::Outcome) {
    let mut placement = Placement::new(sites::customers(7), [[0.5 * MAP; 2]; DEPOTS]);
    let outcome = solve::run(
        &mut placement,
        &mut Xoshiro256PlusPlus::seed_from_u64(run),
        settings,
    )
    .unwrap();

    (placement, outcome)
}

/// Refinement never raises the cost, converges, and leaves the depots stationary.
#[test]
fn refinement_lowers_the_cost_to_a_stationary_point() {
    let (placement, outcome) = hybrid(&short(), 1);
    let mut x = [0.0; 2 * DEPOTS];
    let mut gradient = [0.0; 2 * DEPOTS];
    placement.read_parameters(&mut x);
    placement.gradient(&x, &mut gradient, &mut []);

    assert_eq!(outcome.stop, StopReason::Converged);
    assert!(outcome.refined <= outcome.annealed);
    assert!(outcome.annealed < outcome.initial);
    assert!((outcome.refined - placement.energy()).abs() < 1e-9);
    assert!(gradient.iter().all(|g| g.abs() < 1e-7), "{gradient:?}");
}

/// After a short annealing run, refinement beats spending its evaluations on more
/// proposals, by a wide margin on this seed.
#[test]
fn refinement_beats_more_annealing_on_a_short_budget() {
    let settings = short();
    let (_, outcome) = hybrid(&settings, 1);

    let longer = Settings {
        steps: settings.steps + u64::from(outcome.evaluations),
        ..settings
    };
    let mut alone = Placement::new(sites::customers(7), [[0.5 * MAP; 2]; DEPOTS]);
    let annealed_only = solve::anneal(
        &mut alone,
        &mut Xoshiro256PlusPlus::seed_from_u64(1),
        &longer,
    )
    .unwrap();

    assert!(
        outcome.refined < 0.97 * annealed_only,
        "{} vs {annealed_only}",
        outcome.refined
    );
}

/// The same seeds give the same result, bit for bit.
#[test]
fn runs_are_deterministic() {
    let (first, a) = hybrid(&short(), 5);
    let (second, b) = hybrid(&short(), 5);

    assert_eq!(a, b);
    assert_eq!(first, second);
}

/// Every depot stays on the map.
#[test]
fn depots_stay_on_the_map() {
    let (placement, _) = hybrid(&short(), 2);

    assert!(
        placement
            .layout()
            .depots
            .iter()
            .flatten()
            .all(|c| (0.0..=MAP).contains(c))
    );
}
