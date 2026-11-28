//! Integration tests of `atlas-session`.

use atlas_session::Run;
use tempering::live::{Budget, Session, run_frame};
use tempering_core::Error;

/// Number of proposals after which the documented instance of seed 2026 is valid.
const STEPS: u64 = 300_000;

/// A run packs the scattered start into a valid layout, and the best layout is kept.
#[test]
fn a_run_packs_the_atlas() {
    let mut run = Run::new(2026, STEPS).unwrap();
    let start = run.summary();

    while !run.telemetry().complete {
        run_frame(&mut run, Budget::Steps(4096)).unwrap();
    }

    let best = run.best();
    let telemetry = run.telemetry();

    assert!(!start.valid);
    assert_eq!(telemetry.step, STEPS);
    assert!(telemetry.best_energy <= telemetry.energy);
    assert_eq!(best.overlapping(), 0);
    assert!(best.rects.iter().all(|rect| !rect.overflowing));
    assert!((run.progress() - 1.0).abs() < f64::EPSILON);
}

/// Frames of any size end in the same layout.
#[test]
fn frames_do_not_change_the_layout() {
    let mut whole = Run::new(7, 5_000).unwrap();
    run_frame(&mut whole, Budget::Steps(u32::MAX)).unwrap();

    let mut sliced = Run::new(7, 5_000).unwrap();

    while !sliced.telemetry().complete {
        run_frame(&mut sliced, Budget::WorkUnits(500)).unwrap();
    }

    assert_eq!(sliced.current(), whole.current());
    assert_eq!(sliced.best(), whole.best());
    assert_eq!(sliced.telemetry(), whole.telemetry());
}

/// The layout marks exactly the rectangles that overlap, and the summary agrees.
#[test]
fn layout_flags_agree_with_the_terms() {
    let run = Run::new(3, 10).unwrap();
    let layout = run.current();
    let summary = run.summary();

    for (index, rect) in layout.rects.iter().enumerate() {
        let others_overlap = layout.rects.iter().enumerate().any(|(other, candidate)| {
            other != index
                && rect.x < candidate.x + candidate.width
                && candidate.x < rect.x + rect.width
                && rect.y < candidate.y + candidate.height
                && candidate.y < rect.y + rect.height
        });

        assert_eq!(rect.overlapping, others_overlap, "rectangle {index}");
    }

    assert_eq!(summary.overlap > 0, layout.overlapping() > 0);
    assert_eq!(
        summary.overflow > 0,
        layout.rects.iter().any(|rect| rect.overflowing)
    );
}

/// A run without proposals is refused.
#[test]
fn zero_steps_are_refused() {
    assert!(matches!(Run::new(1, 0), Err(Error::InvalidParameter)));
}
