//! Integration tests of `bridge-session`.

use bridge_session::{Run, Settings};
use temper_san::live::{Budget, Pacer, PacerSettings, Session, Telemetry, run_frame};
use truss_bridge::layout::{MEMBERS, NODES};

/// Settings of a short run, fast enough for debug builds.
fn short() -> Settings {
    Settings {
        steps: 600,
        ..Settings::default()
    }
}

/// Telemetry and figures add up the example's frames.
#[test]
fn telemetry_follows_the_frames() {
    let mut run = Run::new(short()).unwrap();
    let mut iterations = 0;
    let mut proposals = 0;

    while !run.telemetry().complete {
        let frame = run_frame(&mut run, Budget::WorkUnits(3_000)).unwrap();
        let inner = run.last_frame().unwrap();

        assert_eq!(frame.solver_iterations, inner.fem_iterations);
        assert_eq!(frame.spent.work_units, inner.work_units);
        iterations += inner.fem_iterations;
        proposals += inner.accepted + inner.rejected;
    }

    let telemetry = run.telemetry();

    assert_eq!(telemetry.step, 600);
    assert_eq!(telemetry.proposals(), proposals);
    assert_eq!(telemetry.solver_iterations, iterations);
    assert_eq!(run.figures().fem_iterations, iterations);
    assert!(telemetry.best_energy <= telemetry.energy);
    assert!((run.progress() - 1.0).abs() < f64::EPSILON);
}

/// A paced run that starts below the cost of one solve still completes, on the same path
/// as an unpaced one. Only the FEM iteration count differs: each frame that ends on a
/// proposal too expensive for its budget has solved that proposal once in vain.
#[test]
fn a_paced_run_matches_one_large_frame() {
    let mut whole = Run::new(short()).unwrap();
    run_frame(&mut whole, Budget::Steps(u32::MAX)).unwrap();

    let mut sliced = Run::new(short()).unwrap();
    let mut pacer = Pacer::new(PacerSettings {
        initial_work_units: 1,
        ..PacerSettings::default()
    })
    .unwrap();

    while !sliced.telemetry().complete {
        let frame = run_frame(&mut sliced, pacer.budget()).unwrap();
        pacer.record(&frame, 0.001);
    }

    assert_eq!(sliced.best(), whole.best());

    let (sliced, whole) = (sliced.telemetry(), whole.telemetry());

    assert_eq!(
        Telemetry {
            solver_iterations: 0,
            ..sliced
        },
        Telemetry {
            solver_iterations: 0,
            ..whole
        }
    );
    assert!(
        sliced.solver_iterations >= whole.solver_iterations,
        "a proposal that does not fit a work-unit budget is solved again in the next frame"
    );
}

/// The drawing of the ground structure lists every member and every joint, with the
/// supports and loads of the layout and a sagging deck.
#[test]
fn the_ground_structure_is_drawn_completely() {
    let run = Run::new(short()).unwrap();
    let drawing = run.current();

    assert_eq!(drawing.lines.len(), MEMBERS);
    assert_eq!(drawing.joints.len(), NODES);
    assert_eq!(drawing.joints.iter().filter(|joint| joint.pin).count(), 1);
    assert_eq!(
        drawing.joints.iter().filter(|joint| joint.roller).count(),
        1
    );
    assert_eq!(
        drawing
            .joints
            .iter()
            .filter(|joint| joint.load > 0.0)
            .count(),
        5
    );
    assert!(drawing.joints.iter().all(|joint| joint.connected));
    assert!(drawing.peak_displacement > 0.0);
    assert!(
        drawing.joints[3].displacement[1] < 0.0,
        "mid-span deck joint moves down"
    );
    assert_eq!(
        run.best(),
        drawing,
        "at the start the best design is the current one"
    );
}

/// The best drawing follows the best design as the run improves it.
#[test]
fn the_best_drawing_is_reanalyzed() {
    let mut run = Run::new(short()).unwrap();
    let start = run.best();
    run_frame(&mut run, Budget::Steps(u32::MAX)).unwrap();

    let best = run.best();
    let stressed = best
        .lines
        .iter()
        .filter(|line| line.utilization > 0.0)
        .count();

    assert_ne!(best, start);
    assert!(best.lines.len() < MEMBERS);
    assert_eq!(
        stressed,
        best.lines.len(),
        "every member of the best design carries load"
    );
}
