//! The analytic derivatives of the placement against finite differences, and the moves
//! against the annealing contract.

use facility_refinement::moves::Moves;
use facility_refinement::{DEPOTS, MAP, Placement, sites};
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{Proposal, contract};
use tempering_core::gradient::{Differentiable, check};

/// A placement with depots spread over the map.
fn placement() -> Placement {
    Placement::new(
        sites::customers(3),
        [[20.0, 30.0], [70.0, 25.0], [40.0, 80.0], [85.0, 70.0]],
    )
}

/// Gradient and Hessian-vector product match central differences.
#[test]
fn gradient_and_hessian_vector_pass_the_checks() {
    let placement = placement();
    let mut x = [0.0; 2 * DEPOTS];
    tempering_core::gradient::Parameterized::read_parameters(&placement, &mut x);
    let direction = [1.0, -0.5, 0.3, 0.8, -1.2, 0.4, 0.9, -0.7];
    let mut workspace = vec![0.0; check::hessian_vector_workspace_len(&placement)];

    let gradient = check::gradient(&placement, &x, check::default_step(), &mut workspace).unwrap();
    let product = check::hessian_vector(
        &placement,
        &x,
        &direction,
        check::default_step(),
        &mut workspace,
    )
    .unwrap();

    assert!(gradient.is_within(1e-7), "{gradient:?}");
    assert!(product.is_within(1e-6), "{product:?}");
}

/// The value at the current parameters is the annealing energy.
#[test]
fn value_is_the_energy() {
    let placement = placement();
    let mut x = [0.0; 2 * DEPOTS];
    tempering_core::gradient::Parameterized::read_parameters(&placement, &mut x);

    let value = placement.value(&x, &mut []);
    let energy = tempering::ReversibleProblem::energy(&placement);

    assert!((value - energy).abs() <= 1e-12 * energy);
}

/// Every proposed move predicts its energy change and is undone exactly.
#[test]
fn moves_satisfy_the_contract() {
    let mut placement = placement();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let mut moves = Moves;

    for round in 0..500 {
        let temperature = if round % 2 == 0 { 40.0 } else { 0.1 };
        let mv = moves.propose_at(&placement, temperature, &mut rng);

        assert!(contract::delta_residual(&mut placement, &mv).abs() < 1e-9);
        assert!(contract::undo_restores(&mut placement, &mv));

        let delta = tempering::ReversibleProblem::evaluate(&placement, &mv).delta;
        tempering::ReversibleProblem::apply(&mut placement, &mv, delta);
    }

    assert!(
        placement
            .layout()
            .depots
            .iter()
            .flatten()
            .all(|c| (0.0..=MAP).contains(c))
    );
}
