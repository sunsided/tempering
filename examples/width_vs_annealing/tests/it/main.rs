//! Tests of the width-search against annealing example.

use width_vs_annealing::Town;
use width_vs_annealing::annealing;
use width_vs_annealing::town::{Action, Package, PlanError};
use width_vs_annealing::width::{Search, solve};

/// A town small enough for the debug build: a 5 × 5 grid with five packages.
fn small_town() -> Town {
    let routes = [(6, 18), (20, 2), (12, 4), (23, 10), (3, 21)];

    Town::new(
        5,
        routes
            .into_iter()
            .map(|(from, to)| Package { from, to })
            .collect(),
    )
}

/// The executor accepts the plan of an order and rejects broken plans.
#[test]
fn the_executor_checks_plans() {
    let town = small_town();
    let plan = town.plan_for_order(&[0, 1, 2, 3, 4]);

    assert!(town.execute(&plan).is_ok());
    assert_eq!(
        town.execute(&plan[..plan.len() - 1]),
        Err(PlanError::Incomplete)
    );
    assert_eq!(
        town.execute(&[Action::Ride(24)]),
        Err(PlanError::Illegal(0))
    );
    assert_eq!(town.execute(&[Action::Drop]), Err(PlanError::Illegal(0)));
}

/// Width-based search finds a valid plan, never cheaper than the optimum.
#[test]
fn width_based_search_finds_a_valid_plan() {
    let town = small_town();
    let outcome = solve(&town, Search::Siw(2));
    let plan = outcome.plan.expect("SIW(2) solves the small town");
    let rides = town.execute(&plan).expect("its plan is valid");

    assert!(rides >= town.optimum());
    assert_eq!(town.delivery_order(&plan).len(), town.packages().len());
}

/// Annealing the delivery order reaches the optimum of the small town, and its plan is
/// valid and as cheap as it claims.
#[test]
fn annealing_reaches_the_optimum() {
    let town = small_town();
    let outcome = annealing::solve(&town, vec![4, 3, 2, 1, 0], 4_000, 11);
    let plan = town.plan_for_order(&outcome.order);

    assert_eq!(town.execute(&plan), Ok(outcome.rides));
    assert_eq!(outcome.rides, town.optimum());
}

/// The constant-time evaluation of a swap agrees with re-pricing the whole route.
#[test]
fn swap_deltas_match_full_evaluation() {
    use temper_san::ReversibleProblem;

    let town = Town::example();
    let mut route = annealing::Route::new(&town, (0..town.packages().len()).collect());

    for first in 0..town.packages().len() {
        for second in first + 1..town.packages().len() {
            let swap = annealing::Swap::new(first, second);
            let before = route.rides();
            let delta = route.evaluate(&swap).delta;
            let undo = route.apply(&swap, delta);

            assert_eq!(f64::from(route.rides()) - f64::from(before), delta);
            route.undo(undo);
        }
    }
}
