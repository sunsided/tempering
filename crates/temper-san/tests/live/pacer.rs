//! Tests of `Pacer`.

use temper_san::live::{
    Budget, Error, Frame, Pacer, PacerSettings, Progress, Session, StopReason, Telemetry, Work,
    run_frame,
};

use crate::toy::session;

/// Settings with a 10 ms target and no smoothing, so each sample is followed exactly.
fn exact() -> PacerSettings {
    PacerSettings {
        target_seconds: 0.01,
        initial_work_units: 500,
        min_work_units: 10,
        max_work_units: 1_000_000,
        smoothing: 1.0,
    }
}

/// The first budget is the initial one; afterwards throughput times target time.
#[test]
fn budget_follows_the_measured_throughput() {
    let mut pacer = Pacer::new(exact()).unwrap();
    assert_eq!(pacer.budget(), Budget::WorkUnits(500));

    pacer.record_sample(500, 0.001);

    assert_eq!(pacer.throughput(), Some(500_000.0));
    assert_eq!(pacer.work_units(), 5_000);
}

/// Smoothing moves the estimate part of the way towards each new sample.
#[test]
fn smoothing_blends_samples() {
    let settings = PacerSettings {
        smoothing: 0.5,
        ..exact()
    };
    let mut pacer = Pacer::new(settings).unwrap();
    pacer.record_sample(1000, 0.01);
    pacer.record_sample(3000, 0.01);

    assert_eq!(pacer.throughput(), Some(200_000.0));
    assert_eq!(pacer.work_units(), 2_000);
}

/// Budgets stay within the configured range however extreme the measurement.
#[test]
fn budget_is_clamped() {
    let mut pacer = Pacer::new(exact()).unwrap();

    pacer.record_sample(1, 100.0);
    assert_eq!(pacer.work_units(), 10);

    pacer.record_sample(u64::MAX, 1e-9);
    assert_eq!(pacer.work_units(), 1_000_000);
}

/// Samples without information leave the pacer as it was.
#[test]
fn useless_samples_are_ignored() {
    let mut pacer = Pacer::new(exact()).unwrap();
    let untouched = pacer;

    pacer.record_sample(0, 0.01);
    pacer.record_sample(100, 0.0);
    pacer.record_sample(100, -1.0);
    pacer.record_sample(100, f64::NAN);
    pacer.record_sample(100, f64::INFINITY);

    assert_eq!(pacer, untouched);
}

/// Changing the target rescales the budget from the existing estimate.
#[test]
fn target_can_change() {
    let mut pacer = Pacer::new(exact()).unwrap();
    pacer.record_sample(1000, 0.01);
    pacer.set_target_seconds(0.002).unwrap();

    assert_eq!(pacer.work_units(), 200);
    assert_eq!(pacer.set_target_seconds(0.0), Err(Error::InvalidParameter));
    assert_eq!(pacer.work_units(), 200);
}

/// Invalid settings are refused.
#[test]
fn invalid_settings() {
    let cases = [
        PacerSettings {
            target_seconds: 0.0,
            ..exact()
        },
        PacerSettings {
            target_seconds: f64::INFINITY,
            ..exact()
        },
        PacerSettings {
            smoothing: 0.0,
            ..exact()
        },
        PacerSettings {
            smoothing: 1.5,
            ..exact()
        },
        PacerSettings {
            min_work_units: 0,
            ..exact()
        },
        PacerSettings {
            max_work_units: 5,
            ..exact()
        },
    ];

    for settings in cases {
        assert_eq!(
            Pacer::new(settings),
            Err(Error::InvalidParameter),
            "{settings:?}"
        );
    }
}

/// The initial budget is clamped into the range too.
#[test]
fn initial_budget_is_clamped() {
    let settings = PacerSettings {
        initial_work_units: 0,
        ..exact()
    };

    assert_eq!(Pacer::new(settings).unwrap().work_units(), 10);
    assert_eq!(
        Pacer::new(PacerSettings::default()).unwrap().work_units(),
        1024
    );
}

/// A frame that could not afford a single proposal doubles the budget until one fits.
#[test]
fn a_starved_frame_grows_the_budget() {
    let mut pacer = Pacer::new(exact()).unwrap();
    let starved = Frame::between(
        &Telemetry::default(),
        &Telemetry::default(),
        Progress::new(Work::ZERO, StopReason::BudgetExhausted),
    );
    let finished = Frame {
        stop: StopReason::Completed,
        ..starved
    };

    pacer.record(&starved, 0.001);
    assert_eq!(pacer.work_units(), 1_000);

    pacer.record(&finished, 0.001);
    assert_eq!(pacer.work_units(), 1_000, "a finished run is not starved");

    for _ in 0..20 {
        pacer.record(&starved, 0.001);
    }

    assert_eq!(pacer.work_units(), 1_000_000);
}

/// A paced session that is starved at first still runs to completion.
#[test]
fn a_paced_session_completes() {
    let settings = PacerSettings {
        initial_work_units: 1,
        min_work_units: 1,
        ..exact()
    };
    let mut pacer = Pacer::new(settings).unwrap();
    let mut run = session(2);

    for _ in 0..10_000 {
        if run.telemetry().complete {
            return;
        }

        let frame = run_frame(&mut run, pacer.budget()).unwrap();
        pacer.record(&frame, 0.001);
    }

    panic!("the session did not complete");
}
