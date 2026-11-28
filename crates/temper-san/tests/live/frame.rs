//! Tests of `Frame` and `run_frame`.

use temper_san::live::{Budget, Frame, Progress, StopReason, Telemetry, Work, run_frame};

use crate::toy::session;

/// A frame's counters are the change over the frame and add up to the run's totals.
#[test]
fn frames_add_up_to_the_totals() {
    let mut run = session(5);
    let mut accepted = 0;
    let mut rejected = 0;
    let mut work_units = 0;

    for _ in 0..10 {
        let frame = run_frame(&mut run, Budget::WorkUnits(90)).unwrap();
        accepted += frame.accepted;
        rejected += frame.rejected;
        work_units += frame.spent.work_units;

        assert_eq!(
            frame.spent.work_units, 90,
            "each toy proposal costs three units"
        );
        assert_eq!(frame.accepted + frame.rejected, 30);
    }

    let totals = temper_san::live::Session::telemetry(&run);

    assert_eq!(accepted, totals.accepted);
    assert_eq!(rejected, totals.rejected);
    assert_eq!(work_units, 900);
}

/// The acceptance rate is undefined without decisions and a share otherwise.
#[test]
fn acceptance_rate() {
    let progress = Progress::new(Work::ZERO, StopReason::BudgetExhausted);
    let idle = Frame::between(&Telemetry::default(), &Telemetry::default(), progress);

    let after = Telemetry {
        accepted: 3,
        rejected: 1,
        ..Telemetry::default()
    };
    let busy = Frame::between(&Telemetry::default(), &after, progress);

    assert_eq!(idle.acceptance_rate(), None);
    assert_eq!(busy.acceptance_rate(), Some(0.75));
}

/// Counters that went backwards (a restarted session) count as zero, never wrap around.
#[test]
fn a_restart_between_readings_does_not_wrap() {
    let before = Telemetry {
        accepted: 10,
        rejected: 10,
        solver_iterations: 10,
        ..Telemetry::default()
    };
    let progress = Progress::new(Work::ZERO, StopReason::BudgetExhausted);
    let frame = Frame::between(&before, &Telemetry::default(), progress);

    assert_eq!(
        (frame.accepted, frame.rejected, frame.solver_iterations),
        (0, 0, 0)
    );
}
