//! The rest state of projective dynamics against the Newton reference.

use pd_cantilever::Beam;

/// The example's beam.
fn beam() -> Beam {
    Beam::new(5, 0.2, 1000.0, 2e6)
}

/// Relative difference of `a` from `b`.
fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Projective dynamics comes to rest at the static equilibrium Newton's method finds for
/// the same energy, to within the compliance of the pins.
#[test]
fn rest_state_matches_newton() {
    let beam = beam();
    let reference = beam.reference_deflection().unwrap();
    let run = beam.settle(10, 300, 2.0, None).unwrap();

    assert!(reference > 0.04 && reference < 0.06, "{reference}");
    assert!(
        relative(run.deflection, reference) < 5e-4,
        "{} vs {reference}",
        run.deflection
    );
    assert!(run.top_speed < 1e-4, "{run:?}");
}

/// Two iterations per frame are enough to reach the same rest state, only later.
#[test]
fn few_iterations_reach_the_same_rest() {
    let beam = beam();
    let reference = beam.reference_deflection().unwrap();
    let run = beam.settle(2, 600, 2.0, None).unwrap();

    assert!(relative(run.deflection, reference) < 5e-4, "{run:?}");
}

/// A frame budget a quarter of the full cost is respected and still converges.
#[test]
fn frame_budget_is_respected() {
    let beam = beam();
    let full = beam.settle(20, 60, 2.0, None).unwrap();
    let budget = full.max_work / 4;
    let capped = beam.settle(20, 300, 2.0, Some(budget)).unwrap();
    let reference = beam.reference_deflection().unwrap();

    assert!(capped.max_work <= budget);
    assert!(
        capped.min_iterations >= 1 && capped.min_iterations < 20,
        "{capped:?}"
    );
    assert!(relative(capped.deflection, reference) < 5e-4, "{capped:?}");
}
