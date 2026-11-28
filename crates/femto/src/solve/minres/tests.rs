//! Tests of MINRES against dense reference solutions.

extern crate std;

use std::vec;
use std::vec::Vec;

use tempering_core::{Budget, StopReason};

use super::{Minres, MinresWorkspace};
use crate::solve::Criteria;
use crate::solve::preconditioner::{Identity, Jacobi, Preconditioner};
use crate::solve::testing::{Dense, assert_all_close, assert_close};

/// The second-difference matrix of size `n` minus `shift` times the identity: indefinite
/// once `shift` exceeds the smallest eigenvalue.
fn shifted_laplacian(n: usize, shift: f64) -> Dense {
    Dense::from_fn(n, |i, j| match i.abs_diff(j) {
        0 => 2.0 - shift,
        1 => -1.0,
        _ => 0.0,
    })
}

/// A right-hand side without special structure.
fn rhs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| f64::from(u8::try_from(k % 11).unwrap()).sin() + 0.3)
        .collect()
}

/// Solves with MINRES and returns the solution and the solver.
fn solve(
    matrix: &Dense,
    preconditioner: &impl Preconditioner<f64>,
    rhs: &[f64],
    criteria: Criteria<f64>,
) -> (Vec<f64>, Minres<f64>) {
    let mut x = vec![0.0; rhs.len()];
    let mut buffer = vec![0.0; MinresWorkspace::<f64>::required_len(rhs.len(), 0)];
    let mut workspace = MinresWorkspace::for_operator(&mut buffer, matrix).unwrap();
    let mut solver = Minres::new(criteria).unwrap();

    solver
        .solve(matrix, preconditioner, rhs, &mut x, &mut workspace)
        .unwrap();

    (x, solver)
}

/// On a symmetric indefinite matrix MINRES converges to the dense solution, where the
/// conjugate gradient method would fail.
#[test]
fn indefinite_system_is_solved() {
    let matrix = shifted_laplacian(40, 0.5);
    let rhs = rhs(40);
    let (x, solver) = solve(&matrix, &Identity, &rhs, Criteria::relative(1e-12));

    assert!(solver.is_converged());
    assert_all_close(&x, &matrix.solve(&rhs), 1e-8);
}

/// The residual estimate never increases.
#[test]
fn residual_is_monotone() {
    let matrix = shifted_laplacian(30, 0.7);
    let rhs = rhs(30);
    let mut x = vec![0.0; 30];
    let mut buffer = vec![0.0; MinresWorkspace::<f64>::required_len(30, 0)];
    let mut workspace = MinresWorkspace::for_operator(&mut buffer, &matrix).unwrap();
    let mut solver = Minres::new(Criteria::relative(1e-12)).unwrap();
    let mut last = f64::INFINITY;

    while !solver.is_converged() {
        let mut budget = Budget::Steps(1);
        solver
            .advance(
                &matrix,
                &Identity,
                &rhs,
                &mut x,
                &mut workspace,
                &mut budget,
            )
            .unwrap();

        assert!(solver.stats().residual <= last * (1.0 + 1e-12));
        last = solver.stats().residual;
    }
}

/// With a Jacobi preconditioner on a badly scaled positive definite matrix, MINRES
/// converges to the same solution and its preconditioned residual estimate is consistent.
#[test]
fn preconditioned_solve_matches_the_reference() {
    let scale = |i: usize| 1.0 + 9.0 * f64::from(u8::try_from(i % 5).unwrap());
    let base = shifted_laplacian(25, 0.0);
    let matrix = Dense::from_fn(25, |i, j| base.get(i, j) * scale(i) * scale(j));
    let rhs = rhs(25);
    let mut diagonal = vec![0.0; 25];
    let jacobi = Jacobi::new(&matrix, &mut diagonal).unwrap();
    let (x, solver) = solve(&matrix, &jacobi, &rhs, Criteria::relative(1e-13));
    let (_, plain) = solve(&matrix, &Identity, &rhs, Criteria::relative(1e-13));

    assert!(solver.is_converged());
    assert_all_close(&x, &matrix.solve(&rhs), 1e-9);
    assert!(solver.stats().iterations < plain.stats().iterations);
}

/// Slicing the solve into single steps gives bit-identical iterates.
#[test]
fn resumed_solve_is_bit_identical() {
    let matrix = shifted_laplacian(20, 0.3);
    let rhs = rhs(20);
    let (reference, _) = solve(&matrix, &Identity, &rhs, Criteria::relative(1e-12));
    let mut x = vec![0.0; 20];
    let mut buffer = vec![0.0; MinresWorkspace::<f64>::required_len(20, 0)];
    let mut workspace = MinresWorkspace::for_operator(&mut buffer, &matrix).unwrap();
    let mut solver = Minres::new(Criteria::relative(1e-12)).unwrap();

    loop {
        let mut budget = Budget::WorkUnits(1);
        let progress = solver
            .advance(
                &matrix,
                &Identity,
                &rhs,
                &mut x,
                &mut workspace,
                &mut budget,
            )
            .unwrap();

        if progress.is_finished() {
            break;
        }
    }

    assert_eq!(x, reference);
}

/// An iteration limit completes the solve; a zero right-hand side converges at once; a
/// short workspace and bad tolerances are rejected.
#[test]
fn limits_and_invalid_inputs() {
    let matrix = shifted_laplacian(20, 0.3);
    let (_, limited) = solve(
        &matrix,
        &Identity,
        &rhs(20),
        Criteria::relative(1e-14).with_max_iterations(3),
    );
    let (zero, trivial) = solve(&matrix, &Identity, &[0.0; 20], Criteria::relative(1e-12));
    let mut short = vec![0.0; 10];

    assert_eq!(limited.stats().iterations, 3);
    assert!(!limited.is_converged());
    assert!(trivial.is_converged());
    assert_close(zero.iter().map(|v| v.abs()).sum(), 0.0, 0.0);
    assert!(MinresWorkspace::for_operator(&mut short, &matrix).is_err());
    assert!(Minres::new(Criteria::relative(-1.0)).is_err());

    let mut x = vec![0.0; 20];
    let mut buffer = vec![0.0; 120];
    let mut workspace = MinresWorkspace::for_operator(&mut buffer, &matrix).unwrap();
    let mut solver = Minres::new(Criteria::relative(1e-12)).unwrap();
    let progress = solver
        .advance(
            &matrix,
            &Identity,
            &rhs(20),
            &mut x,
            &mut workspace,
            &mut Budget::WorkUnits(0),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::BudgetExhausted);
}

/// A solve saved and restored between every single work unit converges to the same
/// iterate, bit for bit, as an uninterrupted one; a checkpoint with a negative tolerance is
/// refused.
#[cfg(feature = "serde")]
#[test]
fn a_checkpointed_solve_continues_bit_identically() {
    let matrix = shifted_laplacian(20, 0.3);
    let rhs = rhs(20);
    let (reference, reference_solver) = solve(&matrix, &Identity, &rhs, Criteria::relative(1e-12));
    let mut x = vec![0.0; 20];
    let mut buffer = vec![0.0; MinresWorkspace::<f64>::required_len(20, 0)];
    let mut workspace = MinresWorkspace::for_operator(&mut buffer, &matrix).unwrap();
    let mut solver = Minres::new(Criteria::relative(1e-12)).unwrap();

    loop {
        let progress = solver
            .advance(
                &matrix,
                &Identity,
                &rhs,
                &mut x,
                &mut workspace,
                &mut Budget::WorkUnits(1),
            )
            .unwrap();
        let mut bytes = [0_u8; 256];
        let checkpoint = postcard::to_slice(&solver, &mut bytes).expect("a solver fits");
        solver = postcard::from_bytes(checkpoint).expect("a checkpoint reads back");

        if progress.is_finished() {
            break;
        }
    }

    assert_eq!(x, reference);
    assert_eq!(solver, reference_solver);

    let mut invalid = solver;
    invalid.criteria.relative = -1.0;
    let mut bytes = [0_u8; 256];
    let checkpoint = postcard::to_slice(&invalid, &mut bytes).unwrap();

    assert!(postcard::from_bytes::<Minres<f64>>(checkpoint).is_err());
}
