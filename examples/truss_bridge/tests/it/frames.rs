//! Frame budgets and telemetry: slicing changes nothing, and the numbers add up.

use temper_san::{Budget, StepReport};
use truss_bridge::{Frame, Session, Settings};

/// A run short enough for debug builds.
fn short() -> Settings {
    Settings {
        steps: 1_500,
        ..Settings::default()
    }
}

/// Runs a session to the end in frames of `budget` and returns every frame.
fn frames(budget: Budget) -> (Session, Vec<Frame>) {
    let mut session = Session::new(&short()).unwrap();
    let mut frames = Vec::new();

    while !session.is_finished() {
        let mut slice = budget;
        frames.push(session.frame(&mut slice).unwrap());
    }

    (session, frames)
}

/// Steps, small work budgets and large work budgets all take the same path.
#[test]
fn frame_size_does_not_change_the_run() {
    let (whole, _) = frames(Budget::Steps(u32::MAX));

    for budget in [
        Budget::Steps(7),
        Budget::WorkUnits(500),
        Budget::WorkUnits(3_000),
    ] {
        let (sliced, _) = frames(budget);

        assert_eq!(sliced.best_design(), whole.best_design(), "{budget:?}");
        assert_eq!(
            sliced.bridge().design(),
            whole.bridge().design(),
            "{budget:?}"
        );
        assert_eq!(
            sliced.state().best_energy.to_bits(),
            whole.state().best_energy.to_bits()
        );
        assert_eq!(sliced.state().stats, whole.state().stats);
    }
}

/// No frame spends more work units than its budget.
#[test]
fn work_budget_is_never_overdrawn() {
    let (_, frames) = frames(Budget::WorkUnits(800));

    assert!(frames.len() > 10);
    assert!(frames.iter().all(|frame| frame.work_units <= 800));
}

/// The per-frame counters sum to the run totals, and best energy and temperature never rise.
#[test]
fn frames_add_up_to_the_run() {
    // The initial analysis happens when the session is created, before the first frame.
    let initial = *Session::new(&short()).unwrap().bridge().effort();
    let (session, frames) = frames(Budget::WorkUnits(2_000));
    let sum = |field: fn(&Frame) -> u64| frames.iter().map(field).sum::<u64>();
    let last = frames.last().unwrap();
    let stats = session.state().stats;

    assert_eq!(sum(|frame| frame.accepted), stats.accepted);
    assert_eq!(sum(|frame| frame.rejected), stats.rejected);
    assert_eq!(sum(|frame| frame.new_bests), stats.new_bests);
    let effort = session.bridge().effort();

    assert_eq!(
        sum(|frame| frame.fem_solves),
        effort.solves - initial.solves
    );
    assert_eq!(
        sum(|frame| frame.fem_iterations),
        effort.iterations - initial.iterations
    );
    assert_eq!(last.step, short().steps);
    assert!(last.finished && frames.iter().rev().skip(1).all(|frame| !frame.finished));
    assert!(
        frames
            .windows(2)
            .all(|pair| pair[1].best_energy <= pair[0].best_energy)
    );
    assert!(
        frames
            .windows(2)
            .all(|pair| pair[1].temperature < pair[0].temperature)
    );
}

/// An observer passed to `frame_with` sees every decided proposal.
#[test]
fn observer_sees_every_decision() {
    let mut session = Session::new(&short()).unwrap();
    let mut seen = 0_u64;
    let mut accepted = 0_u64;
    let mut observer = |report: &StepReport<f64>| {
        seen += 1;
        accepted += u64::from(report.accepted);
    };

    while !session.is_finished() {
        session
            .frame_with(&mut Budget::WorkUnits(5_000), &mut observer)
            .unwrap();
    }

    assert_eq!(seen, short().steps);
    assert_eq!(accepted, session.state().stats.accepted);
}
