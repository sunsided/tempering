//! Solves the example town both ways and prints plan costs and work.

#![forbid(unsafe_code)]

use width_vs_annealing::width::{Search, solve};
use width_vs_annealing::{Town, annealing};

/// Proposals per annealing run.
const STEPS: u32 = 20_000;

fn main() {
    let town = Town::example();
    let identity: Vec<usize> = (0..town.packages().len()).collect();

    println!(
        "{} packages on a 7 x 7 grid, fewest possible rides {}",
        town.packages().len(),
        town.optimum()
    );
    println!(
        "  in the given order:            {:>3} rides",
        town.execute(&town.plan_for_order(&identity))
            .expect("valid")
    );

    let mut width_order = None;

    for search in [Search::Bfws(1), Search::Bfws(2), Search::Siw(2)] {
        let outcome = solve(&town, search);

        match outcome.plan {
            Some(plan) => {
                let rides = town.execute(&plan).expect("width-based plans are valid");
                println!(
                    "  {:<8} plan:                {rides:>3} rides, {:>7} nodes expanded",
                    search.label(),
                    outcome.expanded
                );
                width_order.get_or_insert_with(|| town.delivery_order(&plan));
            }
            None => println!(
                "  {:<8} found no plan,        {:>7} nodes expanded",
                search.label(),
                outcome.expanded
            ),
        }
    }

    let cold = annealing::solve(&town, identity, STEPS, 7);
    println!(
        "  annealing from the given order: {:>3} rides, {:>7} proposals",
        cold.rides, cold.evaluations
    );

    if let Some(order) = width_order {
        let warm = annealing::solve(&town, order, STEPS, 7);
        println!(
            "  annealing from the BFWS order:  {:>3} rides, {:>7} proposals",
            warm.rides, warm.evaluations
        );
    }
}
