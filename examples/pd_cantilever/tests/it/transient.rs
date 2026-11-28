//! The motion before the beam comes to rest.

use pd_cantilever::Beam;

/// More iterations converge the transient: the first swing at 20 and 40 iterations agrees
/// better than at 5 and 40.
#[test]
fn transient_converges_with_iterations() {
    let beam = Beam::new(5, 0.2, 1000.0, 2e6);
    let swing = |iterations| {
        beam.settle(iterations, pd_cantilever::EARLY_FRAME, 0.0, None)
            .unwrap()
            .early
    };

    let (coarse, medium, fine) = (swing(5), swing(20), swing(40));

    assert!(
        (medium - fine).abs() < (coarse - fine).abs(),
        "{coarse} {medium} {fine}"
    );
    assert!(fine > 0.0);
}

/// The same run twice gives the same numbers, bit for bit.
#[test]
fn deterministic() {
    let beam = Beam::new(3, 0.2, 1000.0, 2e6);

    assert_eq!(
        beam.settle(5, 30, 1.0, None).unwrap(),
        beam.settle(5, 30, 1.0, None).unwrap()
    );
}
