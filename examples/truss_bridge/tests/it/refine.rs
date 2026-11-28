//! The refinement of the joint positions after annealing.

use temper_san::Budget;
use truss_bridge::design::grid_position;
use truss_bridge::layout::{COLUMNS, MAX_OFFSET, NODE_STEP};
use truss_bridge::refine::{self, Refined, refine};
use truss_bridge::{Outcome, Session, Settings};

/// Anneals a short run of 5 000 proposals, which leaves room for the refinement, and
/// refines its best design with the default settings.
fn short_run() -> (Session, Outcome, Refined) {
    let settings = Settings {
        steps: 5_000,
        ..Settings::default()
    };
    let mut session = Session::new(&settings).unwrap();

    while !session.is_finished() {
        session.frame(&mut Budget::WorkUnits(20_000)).unwrap();
    }

    let outcome = session.finish();
    let refined = refine(
        session.best_design(),
        &settings.weights,
        &refine::Settings::default(),
    )
    .unwrap();

    (session, outcome, refined)
}

/// The refinement starts from the annealed energy, lowers it, and stays sound.
#[test]
fn refinement_lowers_the_annealed_energy() {
    let (_, outcome, refined) = short_run();

    assert_eq!(refined.before, outcome.best);
    assert_eq!(refined.before_energy, outcome.best_energy);
    assert!(refined.after.is_sound(), "{:?}", refined.after);
    assert!(
        refined.after_energy < refined.before_energy - 1.0,
        "{} -> {}",
        refined.before_energy,
        refined.after_energy
    );
}

/// The refinement costs a small fraction of the annealing work and reports what it spent.
#[test]
fn refinement_is_cheap_next_to_annealing() {
    let (_, outcome, refined) = short_run();

    assert!(refined.evaluations <= refine::Settings::default().evaluations);
    assert!(refined.effort.solves >= u64::from(refined.evaluations));
    assert!(refined.effort.applications > 0);
    assert!(refined.effort.applications * 20 < outcome.effort.applications);
}

/// The deck stays where it is and every other joint stays in the annealer's box.
#[test]
fn joints_stay_in_their_boxes() {
    let (session, _, refined) = short_run();
    let design = session.best_design();
    let reach = f64::from(MAX_OFFSET) * NODE_STEP;

    for (node, &position) in refined.positions.iter().enumerate() {
        if node < COLUMNS {
            assert_eq!(position, design.position(node));
        } else {
            let grid = grid_position(node);

            for axis in 0..2 {
                assert!((position[axis] - grid[axis]).abs() <= reach + 1e-12);
            }
        }
    }
}

/// The refinement is a function of the design: two runs agree to the last bit.
#[test]
fn refinement_is_deterministic() {
    let (session, _, first) = short_run();
    let second = refine(
        session.best_design(),
        session.bridge().weights(),
        &refine::Settings::default(),
    )
    .unwrap();

    assert_eq!(first, second);
}
