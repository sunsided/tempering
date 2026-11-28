//! Finite-difference checks of the elastic energies through `tempering_core::gradient`.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::material::LinearIsotropic;
use crate::mesh::MeshView;
use tempering_core::gradient::{Differentiable, Lbfgs, LbfgsConfig, check};
use tempering_core::{Budget, StopReason};

use super::AsDifferentiable;
use crate::dynamics::material::{Corotational, Hyperelastic, StableNeoHookean};
use crate::dynamics::testing::{bar, flatten, noise};
use crate::dynamics::{ElasticBody, StaticProblem};

/// The linear material the nonlinear ones are derived from.
fn linear() -> LinearIsotropic<f64> {
    LinearIsotropic::from_young_poisson(50.0, 0.3).unwrap()
}

/// The rest positions of a bar of two cubes, sheared and perturbed but not inverted.
fn deformed(nodes: &[[f64; 3]]) -> Vec<f64> {
    flatten(nodes)
        .into_iter()
        .enumerate()
        .map(|(index, position)| position * 1.1 + 0.06 * noise(index))
        .collect()
}

/// Asserts that gradient and Hessian action of a bar with `material` match finite
/// differences of the energy and of the gradient.
fn assert_derivatives(material: impl Hyperelastic<f64>) {
    let (nodes, cells) = bar(2);
    let body = AsDifferentiable::new(ElasticBody::new(
        MeshView::new(&nodes, &cells).unwrap(),
        material,
    ));
    let x = deformed(&nodes);
    let direction: Vec<f64> = (0..x.len()).map(|index| noise(index + 31)).collect();
    let mut workspace = vec![0.0; check::hessian_vector_workspace_len(&body)];

    let gradient = check::gradient(&body, &x, check::default_step(), &mut workspace).unwrap();
    let slope =
        check::directional(&body, &x, &direction, check::default_step(), &mut workspace).unwrap();
    let product =
        check::hessian_vector(&body, &x, &direction, check::default_step(), &mut workspace)
            .unwrap();

    assert!(gradient.is_within(1e-6), "gradient {gradient:?}");
    assert!(slope.is_within(1e-7), "slope {slope:?}");
    assert!(product.is_within(1e-6), "Hessian action {product:?}");
}

/// The corotational body passes all three checks.
#[test]
fn corotational_derivatives() {
    assert_derivatives(Corotational::new(&linear()));
}

/// The stable Neo-Hookean body passes all three checks.
#[test]
fn neo_hookean_derivatives() {
    assert_derivatives(StableNeoHookean::new(&linear()).unwrap());
}

/// An inverted state is reported as NaN, not as a panic or a bogus number.
#[test]
fn inverted_state_is_nan() {
    let (nodes, cells) = bar(1);
    let body = AsDifferentiable::new(ElasticBody::new(
        MeshView::new(&nodes, &cells).unwrap(),
        Corotational::new(&linear()),
    ));
    let mirrored: Vec<f64> = flatten(&nodes)
        .chunks(3)
        .flat_map(|p| [-p[0], p[1], p[2]])
        .collect();
    let mut gradient = vec![0.0; mirrored.len()];

    assert!(body.value(&mirrored, &mut []).is_nan());
    assert!(body.gradient(&mirrored, &mut gradient, &mut []).is_nan());
    assert!(gradient.iter().all(|g| g.is_nan()));
}

/// The load that pulls the two end faces of a bar of `n` cubes apart with `force` per node.
fn end_pull(nodes: &[[f64; 3]], length: f64, force: f64) -> Vec<f64> {
    let mut load = vec![0.0; 3 * nodes.len()];

    for (node, position) in nodes.iter().enumerate() {
        if position[0] == 0.0 {
            load[3 * node] = -force;
        } else if (position[0] - length).abs() < 1e-12 {
            load[3 * node] = force;
        }
    }

    load
}

/// L-BFGS, which uses only gradients, finds the static equilibrium the residual describes:
/// a bar pulled apart at its ends stretches until the internal forces balance the load.
#[test]
fn lbfgs_minimizes_a_static_problem() {
    let (nodes, cells) = bar(2);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let body = ElasticBody::new(mesh, StableNeoHookean::new(&linear()).unwrap());
    let load = end_pull(&nodes, 2.0, 2.0);
    let problem = AsDifferentiable::new(StaticProblem::new(&body, &load).unwrap());

    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-8)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&problem)];
    let mut x = flatten(&nodes);

    let progress = solver
        .advance(
            &problem,
            &mut x,
            &mut workspace,
            &mut Budget::Evaluations(20_000),
        )
        .unwrap();

    let mut gradient = vec![0.0; x.len()];
    problem.gradient(&x, &mut gradient, &mut []);
    let stretched = x[3 * (nodes.len() - 1)] - x[0];

    assert_eq!(progress.stop, StopReason::Converged, "{:?}", solver.stats());
    assert!(gradient.iter().all(|g| g.abs() <= 1e-8));
    assert!(stretched > 2.0, "{stretched}");
}
