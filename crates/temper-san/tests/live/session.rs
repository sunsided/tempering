//! Tests of `AnnealSession`.

use temper_san::live::{Budget, Session, run_frame};

use crate::toy::{Line, STEPS, session};

/// The session reports the annealer's counters, energies and temperature.
#[test]
fn telemetry_mirrors_the_annealer() {
    let mut run = session(1);
    run.advance(&mut Budget::Steps(500)).unwrap();

    let telemetry = run.telemetry();
    let state = *run.annealer().state();

    assert_eq!(telemetry.step, 500);
    assert_eq!(telemetry.energy.to_bits(), state.energy.to_bits());
    assert_eq!(telemetry.best_energy.to_bits(), state.best_energy.to_bits());
    assert_eq!(telemetry.accepted, state.stats.accepted);
    assert_eq!(telemetry.rejected, state.stats.rejected);
    assert_eq!(telemetry.temperature, Some(run.annealer().temperature()));
    assert_eq!(telemetry.solver_iterations, 0);
    assert!(!telemetry.complete);
}

/// Frames of any size walk the same path as one large call.
///
/// A toy proposal costs three work units, so smaller frames could never afford one.
#[test]
fn frame_size_does_not_change_the_run() {
    let mut whole = session(9);
    run_frame(&mut whole, Budget::Steps(u32::MAX)).unwrap();

    for units in [3, 7, 64, 1000] {
        let mut sliced = session(9);

        while !sliced.telemetry().complete {
            run_frame(&mut sliced, Budget::WorkUnits(units)).unwrap();
        }

        assert_eq!(
            sliced.telemetry(),
            whole.telemetry(),
            "frames of {units} work units"
        );
        assert_eq!(sliced.problem(), whole.problem());
    }
}

/// A finished run reports completion and spends nothing on further frames.
#[test]
fn a_complete_run_stays_put() {
    let mut run = session(3);
    run_frame(&mut run, Budget::Steps(u32::MAX)).unwrap();

    let done = run.telemetry();
    let frame = run_frame(&mut run, Budget::Steps(100)).unwrap();

    assert!(done.complete);
    assert_eq!(done.step, STEPS);
    assert_eq!(frame.spent.steps, 0);
    assert_eq!(run.telemetry(), done);
}

/// Changing the problem through `parts_mut` and resyncing is seen by the telemetry.
#[test]
fn resync_picks_up_external_changes() {
    let mut run = session(4);
    let (_, problem, _, _) = run.parts_mut();
    *problem = Line(2);
    run.resync().unwrap();

    let telemetry = run.telemetry();

    assert_eq!(telemetry.energy.to_bits(), 4.0_f64.to_bits());
    assert_eq!(telemetry.best_energy.to_bits(), 4.0_f64.to_bits());
}
