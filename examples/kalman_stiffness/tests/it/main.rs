//! Tests of the stiffness tracking example.

use kalman_stiffness::{Cantilever, Experiment, run};

/// A stiffer region deflects less, and the response is not a single modulus scaling.
#[test]
fn the_model_responds_to_each_region() {
    let model = Cantilever::new().unwrap();
    let base = model.deflections(1000.0, 1000.0).unwrap();
    let soft_tip = model.deflections(1000.0, 500.0).unwrap();
    let soft_root = model.deflections(500.0, 1000.0).unwrap();

    assert!(soft_tip[1] > base[1] && soft_root[1] > base[1]);
    assert!(
        (soft_tip[0] - base[0]).abs() < 0.05 * base[0],
        "the tip half barely moves mid-span"
    );
    assert!(
        soft_root[0] > 1.5 * base[0],
        "the root half carries the mid-span deflection"
    );
}

/// Halving both moduli doubles both deflections: the model is linear elastic.
#[test]
fn scaling_both_moduli_scales_the_deflections() {
    let model = Cantilever::new().unwrap();
    let stiff = model.deflections(1000.0, 800.0).unwrap();
    let soft = model.deflections(500.0, 400.0).unwrap();

    for (soft, stiff) in soft.iter().zip(stiff) {
        assert!((soft / stiff - 2.0).abs() < 1e-9);
    }
}

/// The filter recovers the constant root modulus and follows the degrading tip, with
/// errors its own spread accounts for.
#[test]
fn the_filter_tracks_both_moduli() {
    let model = Cantilever::new().unwrap();
    let experiment = Experiment::DEGRADING_TIP;
    let samples = run(&model, &experiment).unwrap();
    let last = samples.last().unwrap();
    let settled = &samples[50..];
    let consistent = settled
        .iter()
        .filter(|sample| sample.is_consistent(3.0))
        .count();

    assert_eq!(samples.len(), 200);
    assert!(
        (last.estimate[0] / last.truth[0] - 1.0).abs() < 0.03,
        "{last:?}"
    );
    assert!(
        (last.estimate[1] / last.truth[1] - 1.0).abs() < 0.05,
        "{last:?}"
    );
    assert!(
        consistent * 100 >= settled.len() * 95,
        "{consistent} of {}",
        settled.len()
    );
    assert!(last.spread[0] < 0.25 * experiment.prior_spread);
}
