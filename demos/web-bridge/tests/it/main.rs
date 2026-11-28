//! Native tests of the browser bridge demo's core.

use web_bridge::{Demo, JOINT_FIELDS, LINE_FIELDS, joint_records, line_records};

/// Frames advance the run, report FEM work and feed the pacer.
#[test]
fn frames_advance_and_report_fem_work() {
    let mut demo = Demo::new(2026, 500, 0.004).unwrap();

    demo.advance().unwrap();
    demo.record_time(0.000_5);

    let frame = demo.last_frame().unwrap();

    assert!(frame.spent.work_units > 0);
    assert!(frame.solver_iterations > 0);
    assert!(demo.telemetry().step > 0);
    assert!(
        demo.pacer().work_units() > 2_000,
        "a fast frame raises the budget"
    );
}

/// Records have a fixed width and carry the members and joints of the drawing.
#[test]
fn records_are_flat() {
    let demo = Demo::new(1, 100, 0.004).unwrap();
    let drawing = demo.run().current();
    let mut out = Vec::new();

    line_records(&drawing, &mut out);
    assert_eq!(out.len(), drawing.lines.len() * LINE_FIELDS);

    joint_records(&drawing, &mut out);
    assert_eq!(out.len(), drawing.joints.len() * JOINT_FIELDS);

    let pins = out
        .as_chunks::<JOINT_FIELDS>()
        .0
        .iter()
        .filter(|record| (record[5] - 5.0).abs() < 0.5)
        .count();

    assert_eq!(pins, 1, "one pinned, connected joint");
}

/// Invalid parameters are refused.
#[test]
fn invalid_parameters() {
    assert!(Demo::new(1, 0, 0.004).is_err());
    assert!(Demo::new(1, 10, -1.0).is_err());
}
