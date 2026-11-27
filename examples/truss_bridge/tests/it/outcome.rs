//! The documented scenario: what a full run is expected to achieve.
//!
//! The bounds are deliberately looser than the numbers in the README, so that a change of
//! the random stream or of rounding does not break the test, while a real regression does.
//! One seed keeps the test under twenty seconds in a debug build; the README lists others.

use temper_san::Budget;
use truss_bridge::{Outcome, Session, Settings};

/// Runs the default scenario in frames of 20 000 work units, like the binary.
fn documented() -> (Session, Outcome) {
    let mut session = Session::new(&Settings::default()).unwrap();

    while !session.is_finished() {
        session.frame(&mut Budget::WorkUnits(20_000)).unwrap();
    }

    let outcome = session.finish();

    (session, outcome)
}

/// The documented run ends in a sound bridge of a fraction of the initial mass.
#[test]
fn documented_scenario_finds_a_light_sound_bridge() {
    let (session, outcome) = documented();
    let best = outcome.best;

    assert_eq!(session.bridge().design(), session.best_design());
    assert!(outcome.initial.is_sound());
    assert!(best.is_sound(), "{best:?}");

    // From 4.1 t of steel to well under a sixth of that.
    assert!(best.mass < 650.0, "{best:?}");

    // Stiffness is traded for mass, but within reason.
    assert!(best.compliance < 6_000.0, "{best:?}");
    assert!(session.bridge().response().peak_displacement() < 0.05);
    assert!(outcome.best_energy < 0.25 * outcome.initial_energy);
}
