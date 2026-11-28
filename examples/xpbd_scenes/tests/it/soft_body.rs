//! The soft block lands, keeps its volume and comes to rest.

use xpbd_scenes::SoftBody;

/// An incompressible block dropped from half a metre rests on the ground with its shape
/// and volume intact.
#[test]
fn block_lands_and_rests() {
    let mut block = SoftBody::new([2, 2, 2], 0.1, 0.5, 1.0, [1e-5, 0.0]);

    let summary = block.simulate(180, 10).unwrap();

    assert_eq!(block.tetrahedra(), 48);
    assert!((summary.volume_ratio - 1.0).abs() < 0.01, "{summary:?}");
    assert!(
        summary.lowest >= -1e-9 && summary.lowest < 1e-3,
        "{summary:?}"
    );
    assert!((summary.highest - 0.2).abs() < 0.01, "{summary:?}");
    assert!(summary.top_speed < 0.01, "{summary:?}");
}

/// A compressible block squashes under its own weight more than a stiff one.
#[test]
fn compliance_makes_it_softer() {
    let height = |compliance: [f64; 2]| {
        let mut block = SoftBody::new([2, 2, 2], 0.1, 0.05, 50.0, compliance);
        block.simulate(240, 10).unwrap().highest
    };

    let stiff = height([1e-7, 0.0]);
    let soft = height([1e-3, 1e-3]);

    assert!(soft < stiff - 0.005, "soft {soft} vs stiff {stiff}");
}
