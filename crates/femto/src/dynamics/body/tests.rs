//! Tests of the elastic body against finite differences and physical invariants.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::Error;
use crate::material::LinearIsotropic;
use crate::mesh::MeshView;
use crate::operator::{JacobianAction, ResidualOperator};

use super::{ElasticBody, gravity_load, lumped_mass};
use crate::dynamics::Objective;
use crate::dynamics::material::{Corotational, Hyperelastic, StableNeoHookean};
use crate::dynamics::tensor;
use crate::dynamics::testing::{assert_all_close, bar, flatten, noise, rotation};

/// The linear material the nonlinear ones are derived from.
fn linear() -> LinearIsotropic<f64> {
    LinearIsotropic::from_young_poisson(50.0, 0.3).unwrap()
}

/// Node positions of the mesh after a rotation, a translation and a perturbation of every
/// coordinate by up to `amplitude`.
fn deformed(nodes: &[[f64; 3]], amplitude: f64) -> Vec<f64> {
    let turn = rotation([0.3, -1.0, 0.6], 1.2);
    let moved: Vec<[f64; 3]> = nodes
        .iter()
        .map(|node| tensor::mul_vec(&turn, node).map(|component| component + 0.7))
        .collect();

    flatten(&moved)
        .into_iter()
        .enumerate()
        .map(|(index, position)| position + amplitude * noise(index))
        .collect()
}

/// A direction in the space of node positions without special structure.
fn direction(len: usize, seed: usize) -> Vec<f64> {
    (0..len).map(|index| noise(index + seed)).collect()
}

/// Returns `a . b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(left, right)| left * right).sum()
}

/// Returns `x + scale * direction`.
fn offset(x: &[f64], scale: f64, direction: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(direction)
        .map(|(position, change)| position + scale * change)
        .collect()
}

/// Returns the internal forces of `body` at `x`.
fn forces(body: &impl Objective<f64>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    body.residual(x, &mut out, &mut []).unwrap();

    out
}

/// Asserts that forces and tangent of a body with `material` are the derivatives of its
/// energy, that the tangent is symmetric and that the forces are in equilibrium.
fn assert_consistent(material: impl Hyperelastic<f64>) {
    let (nodes, cells) = bar(2);
    let body = ElasticBody::new(MeshView::new(&nodes, &cells).unwrap(), material);
    let x = deformed(&nodes, 0.08);
    let (u, v) = (direction(x.len(), 100), direction(x.len(), 200));
    let step = 1e-6;
    let force = forces(&body, &x);

    let value = |at: &[f64]| body.value(at, &mut []).unwrap();
    let slope = (value(&offset(&x, step, &u)) - value(&offset(&x, -step, &u))) / (2.0 * step);
    assert!((slope - dot(&force, &u)).abs() < 1e-6, "{slope}");

    let mut tangent = vec![0.0; x.len()];
    body.apply_jacobian(&x, &u, &mut tangent, &mut []).unwrap();
    let difference: Vec<f64> = forces(&body, &offset(&x, step, &u))
        .iter()
        .zip(forces(&body, &offset(&x, -step, &u)))
        .map(|(forward, backward)| (forward - backward) / (2.0 * step))
        .collect();
    assert_all_close(&tangent, &difference, 1e-5);

    let mut other = vec![0.0; x.len()];
    body.apply_jacobian(&x, &v, &mut other, &mut []).unwrap();
    assert!((dot(&tangent, &v) - dot(&other, &u)).abs() < 1e-9);

    assert_in_equilibrium(&force, &x);
}

/// Asserts that internal forces have no resultant and no moment about the origin.
fn assert_in_equilibrium(force: &[f64], x: &[f64]) {
    let mut resultant = [0.0; 3];
    let mut moment = [0.0; 3];

    for (node_force, position) in force.chunks_exact(3).zip(x.chunks_exact(3)) {
        for axis in 0..3 {
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            resultant[axis] += node_force[axis];
            moment[axis] += position[next] * node_force[last] - position[last] * node_force[next];
        }
    }

    assert_all_close(&resultant, &[0.0; 3], 1e-10);
    assert_all_close(&moment, &[0.0; 3], 1e-10);
}

/// The corotational body is consistent.
#[test]
fn corotational_body_is_consistent() {
    assert_consistent(Corotational::new(&linear()));
}

/// The Stable Neo-Hookean body is consistent.
#[test]
fn stable_neo_hookean_body_is_consistent() {
    assert_consistent(StableNeoHookean::new(&linear()).unwrap());
}

/// A rigidly moved body stores no energy and exerts no forces.
#[test]
fn rigid_motion_is_free() {
    let (nodes, cells) = bar(3);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let x = deformed(&nodes, 0.0);
    let zero = vec![0.0; x.len()];

    let stable = ElasticBody::new(mesh, StableNeoHookean::new(&linear()).unwrap());
    assert!(stable.value(&x, &mut []).unwrap().abs() < 1e-11);
    assert_all_close(&forces(&stable, &x), &zero, 1e-10);
    assert!((stable.min_volume_ratio(&x).unwrap() - 1.0).abs() < 1e-12);

    let corotational = ElasticBody::new(mesh, Corotational::new(&linear()));
    assert!(corotational.value(&x, &mut []).unwrap().abs() < 1e-11);
    assert_all_close(&forces(&corotational, &x), &zero, 1e-10);
}

/// Mirroring the body inverts every cell: the volume ratio reports it, the corotational
/// material refuses and Stable Neo-Hookean stays finite.
#[test]
fn inversion_is_reported() {
    let (nodes, cells) = bar(1);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let mirrored: Vec<[f64; 3]> = nodes.iter().map(|&[x, y, z]| [x, y, -z]).collect();
    let x = flatten(&mirrored);

    let stable = ElasticBody::new(mesh, StableNeoHookean::new(&linear()).unwrap());
    assert!((stable.min_volume_ratio(&x).unwrap() + 1.0).abs() < 1e-12);
    assert!(stable.value(&x, &mut []).unwrap().is_finite());
    assert!(forces(&stable, &x).iter().all(|force| force.is_finite()));

    let corotational = ElasticBody::new(mesh, Corotational::new(&linear()));
    assert_eq!(corotational.value(&x, &mut []), Err(Error::InvertedElement));
}

/// Slices of the wrong length are rejected.
#[test]
fn dimensions_are_checked() {
    let (nodes, cells) = bar(1);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let body = ElasticBody::new(mesh, StableNeoHookean::new(&linear()).unwrap());
    let mismatch = Error::DimensionMismatch {
        expected: 24,
        provided: 23,
    };

    assert_eq!(body.dim(), 24);
    assert_eq!(body.value(&[0.0; 23], &mut []), Err(mismatch));
    assert_eq!(
        body.residual(&[0.0; 23], &mut [0.0; 24], &mut []),
        Err(mismatch)
    );
    assert_eq!(lumped_mass(&mesh, 1.0, &mut [0.0; 23]), Err(mismatch));
}

/// The lumped masses add up to the mass of the body, and the weight to mass times gravity.
#[test]
fn mass_and_weight_add_up() {
    let (nodes, cells) = bar(3);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let mut mass = vec![0.0; nodes.len() * 3];
    let mut weight = vec![0.0; nodes.len() * 3];

    lumped_mass(&mesh, 2.5, &mut mass).unwrap();
    gravity_load(&mass, [0.0, -10.0, 1.0], &mut weight).unwrap();

    let total = |values: &[f64], axis: usize| -> f64 { values.iter().skip(axis).step_by(3).sum() };
    assert!((total(&mass, 0) - 7.5).abs() < 1e-12);
    assert!((total(&mass, 2) - 7.5).abs() < 1e-12);
    assert!(total(&weight, 0).abs() < 1e-12);
    assert!((total(&weight, 1) + 75.0).abs() < 1e-12);
    assert!((total(&weight, 2) - 7.5).abs() < 1e-12);
    assert!(mass.iter().all(|&entry| entry > 0.0));
}

/// The Hessian diagonal agrees with the tangent applied to unit displacements.
#[test]
fn hessian_diagonal_matches_the_tangent() {
    let (nodes, cells) = bar(2);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let body = ElasticBody::new(mesh, StableNeoHookean::new(&linear()).unwrap());
    let x = deformed(&nodes, 0.08);
    let mut diagonal = vec![0.0; x.len()];
    body.hessian_diagonal(&x, &mut diagonal, &mut []).unwrap();

    let expected: Vec<f64> = (0..x.len())
        .map(|dof| {
            let mut unit = vec![0.0; x.len()];
            let mut column = vec![0.0; x.len()];
            unit[dof] = 1.0;
            body.apply_jacobian(&x, &unit, &mut column, &mut [])
                .unwrap();

            column[dof]
        })
        .collect();

    assert_all_close(&diagonal, &expected, 1e-10);
    assert!(diagonal.iter().all(|&entry| entry > 0.0));
}
