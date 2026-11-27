//! Properties of the elastic body that hold without time stepping.

use femto::dynamics::Objective;
use femto::operator::ResidualOperator;
use soft_body_tet::scene::{LENGTH, SIDE};
use soft_body_tet::{Cantilever, Model};

use crate::bar;

/// Returns the internal forces of the bar at `positions`.
fn forces(bar: &Cantilever, positions: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; positions.len()];
    bar.body().residual(positions, &mut out, &mut []).unwrap();

    out
}

/// Returns the rest shape twisted about the axis of the bar by `angle` radians at the free
/// end, growing linearly along the length, on top of a rigid rotation by `angle` about
/// the vertical axis.
fn twisted(bar: &Cantilever, angle: f64) -> Vec<f64> {
    bar.block
        .nodes
        .iter()
        .flat_map(|&[x, y, z]| {
            let (sin, cos) = (angle * x / LENGTH).sin_cos();
            let (v, w) = (y - 0.5 * SIDE, z - 0.5 * SIDE);
            let twisted = [x, cos * v - sin * w, sin * v + cos * w];
            let (sin, cos) = angle.sin_cos();

            [
                cos * twisted[0] + sin * twisted[2],
                twisted[1],
                cos * twisted[2] - sin * twisted[0],
            ]
        })
        .collect()
}

/// The undeformed bar stores no energy and exerts no forces.
#[test]
fn rest_state_is_force_free() {
    for model in [Model::stable_neo_hookean(), Model::corotational()] {
        let bar = Cantilever::new(2, model).unwrap();
        let rest = bar.rest_positions();

        assert!(bar.body().value(&rest, &mut []).unwrap().abs() < 1e-9);
        assert!(forces(&bar, &rest).iter().all(|force| force.abs() < 1e-9));
        assert!(bar.tip_deflection(&rest).abs() < 1e-15);
    }
}

/// Energies and forces stay finite under large rotations and twists, a rigid rotation
/// stores nothing, and internal forces always balance.
#[test]
fn large_rotations_keep_energy_finite_and_forces_balanced() {
    for model in [Model::stable_neo_hookean(), Model::corotational()] {
        let bar = Cantilever::new(2, model).unwrap();
        let mut previous = 0.0;

        for quarter_turns in 1..=4 {
            let positions = twisted(
                &bar,
                f64::from(quarter_turns) * core::f64::consts::FRAC_PI_2,
            );
            let energy = bar.body().value(&positions, &mut []).unwrap();
            let force = forces(&bar, &positions);
            let largest = force
                .iter()
                .fold(0.0_f64, |max, entry| max.max(entry.abs()));

            assert!(energy.is_finite() && energy > previous, "{energy}");
            assert!(largest.is_finite() && largest > 1.0);

            for axis in 0..3 {
                let resultant: f64 = force.iter().skip(axis).step_by(3).sum();
                assert!(resultant.abs() < 1e-9 * largest, "{resultant}");
            }

            previous = energy;
        }
    }
}

/// The static tip deflection grows towards a limit as the mesh is refined: linear
/// tetrahedra are too stiff on coarse meshes, and each refinement adds less.
#[test]
fn equilibrium_converges_under_mesh_refinement() {
    let deflections: Vec<f64> = (1..=3)
        .map(|refinement| {
            let bar = bar(refinement);

            bar.tip_deflection(&bar.equilibrium().unwrap())
        })
        .collect();
    let first = deflections[1] - deflections[0];
    let second = deflections[2] - deflections[1];

    assert!(first > 0.0 && second > 0.0, "{deflections:?}");
    assert!(second < 0.75 * first, "{deflections:?}");
}

/// Both material models describe the same bar: their equilibria agree to within a fifth.
#[test]
fn models_agree_on_the_equilibrium() {
    let stable = bar(1);
    let corotational = Cantilever::new(1, Model::corotational()).unwrap();
    let a = stable.tip_deflection(&stable.equilibrium().unwrap());
    let b = corotational.tip_deflection(&corotational.equilibrium().unwrap());

    assert!(a > 0.1 && (a - b).abs() < 0.2 * a, "{a} against {b}");
}
