//! `Continuous` honors the contract of a reversible problem.

use nalgebra::{SVector, Vector3};
use temper_san::contract::delta_residual;
use temper_san::nalgebra::Continuous;
use temper_san::{ReversibleProblem, Snapshot};

/// A smooth function with coupled coordinates and no symmetry.
fn objective(p: &Vector3<f64>) -> f64 {
    (p.x - 1.0).powi(2) + 3.0 * (p.y + 0.5 * p.x).powi(2) + (p.z * p.x).sin()
}

/// Displacements of very different sizes and directions.
fn displacements() -> impl Iterator<Item = Vector3<f64>> {
    (0..40_u32).map(|k| {
        let t = f64::from(k);

        Vector3::new((t * 0.7).sin(), (t * 1.3).cos() * 0.01, t * 0.05 - 1.0)
    })
}

/// The evaluated change is the true change of the objective.
#[test]
fn delta_matches_the_objective() {
    let mut problem = Continuous::new(objective, Vector3::new(0.3, -0.2, 1.7));

    for displacement in displacements() {
        assert!(delta_residual(&mut problem, &displacement).abs() < 1e-12);

        let delta = problem.evaluate(&displacement).delta;
        let _ = problem.apply(&displacement, delta);
    }

    assert!((problem.energy() - objective(problem.position())).abs() < 1e-10);
}

/// Undo restores position and cached value bit for bit.
#[test]
fn undo_is_exact() {
    let start = Vector3::new(0.1, 0.2, 0.3);
    let mut problem = Continuous::new(objective, start);
    let energy = problem.energy();

    for displacement in displacements() {
        let delta = problem.evaluate(&displacement).delta;
        let undo = problem.apply(&displacement, delta);
        assert_ne!(problem.position(), &start);
        problem.undo(undo);

        assert_eq!(problem.position(), &start);
        assert_eq!(problem.energy().to_bits(), energy.to_bits());
    }
}

/// A snapshot restores the position and re-evaluates the objective; `refresh` removes the
/// rounding the cache picked up.
#[test]
fn snapshot_and_refresh_recompute_the_value() {
    let mut problem = Continuous::new(objective, Vector3::zeros());
    let mut saved = SVector::zeros();
    problem.snapshot_into(&mut saved);

    for displacement in displacements() {
        let delta = problem.evaluate(&displacement).delta;
        let _ = problem.apply(&displacement, delta);
    }

    problem.refresh();
    assert_eq!(
        problem.energy().to_bits(),
        objective(problem.position()).to_bits()
    );

    problem.restore_from(&saved);
    assert_eq!(problem.position(), &Vector3::zeros());
    assert_eq!(
        problem.energy().to_bits(),
        objective(&Vector3::zeros()).to_bits()
    );
    assert_eq!(problem.into_position(), saved);
}
