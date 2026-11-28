//! Native tests of the browser demo's core.

use web_atlas::{Demo, RECT_FIELDS, RECT_OVERLAPPING};

/// Frames advance the run, and the pacer reacts to the reported time.
#[test]
fn frames_advance_and_pace() {
    let mut demo = Demo::new(2026, 100_000, 0.004).unwrap();
    let initial = demo.pacer().work_units();

    demo.advance().unwrap();
    let spent = demo.last_frame().unwrap().spent.work_units;
    demo.record_time(0.000_1);

    assert!(spent > 0 && spent <= initial);
    assert!(demo.telemetry().step > 0);
    assert!(
        demo.pacer().work_units() > initial,
        "a fast frame raises the budget"
    );
}

/// Rectangles are written as flat records with consistent overlap flags.
#[test]
fn rects_are_flat_records() {
    let demo = Demo::new(3, 1_000, 0.004).unwrap();
    let mut out = Vec::new();
    demo.rects(false, &mut out);

    let overlapping = out
        .as_chunks::<RECT_FIELDS>()
        .0
        .iter()
        .filter(|record| record[4] & RECT_OVERLAPPING != 0)
        .count();

    assert_eq!(out.len(), atlas_session::RECTS * RECT_FIELDS);
    assert_eq!(overlapping, demo.run().current().overlapping());

    demo.rects(true, &mut out);
    assert_eq!(
        out.len(),
        atlas_session::RECTS * RECT_FIELDS,
        "the buffer is replaced"
    );
}

/// Invalid parameters are refused.
#[test]
fn invalid_parameters() {
    assert!(Demo::new(1, 0, 0.004).is_err());
    assert!(Demo::new(1, 10, 0.0).is_err());

    let mut demo = Demo::new(1, 10, 0.004).unwrap();
    assert!(demo.set_target_seconds(f64::NAN).is_err());
}
