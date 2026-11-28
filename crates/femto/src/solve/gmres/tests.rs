//! Tests of restarted GMRES against dense reference solutions.

extern crate std;

use std::vec;
use std::vec::Vec;

use tempering_core::{Budget, StopReason};

use super::{Gmres, GmresWorkspace};
use crate::solve::Criteria;
use crate::solve::preconditioner::{Identity, Jacobi, Preconditioner};
use crate::solve::testing::{Dense, assert_all_close};

/// A one-dimensional convection-diffusion matrix: `2` on the diagonal, `-1 - peclet` below
/// and `-1 + peclet` above. Not symmetric for a non-zero Péclet number.
fn convection_diffusion(n: usize, peclet: f64) -> Dense {
    Dense::from_fn(n, |i, j| {
        if i == j {
            2.0
        } else if j + 1 == i {
            -1.0 - peclet
        } else if i + 1 == j {
            -1.0 + peclet
        } else {
            0.0
        }
    })
}

/// A right-hand side without special structure.
fn rhs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| f64::from(u8::try_from(k % 13).unwrap()).cos())
        .collect()
}

/// Solves with GMRES(`restart`) and returns the solution and the solver.
fn solve(
    matrix: &Dense,
    preconditioner: &impl Preconditioner<f64>,
    rhs: &[f64],
    restart: usize,
    criteria: Criteria<f64>,
) -> (Vec<f64>, Gmres<f64>) {
    let mut x = vec![0.0; rhs.len()];
    let mut buffer = vec![0.0; GmresWorkspace::<f64>::required_len(rhs.len(), restart, 0)];
    let mut workspace = GmresWorkspace::for_operator(&mut buffer, matrix, restart).unwrap();
    let mut solver = Gmres::new(criteria).unwrap();

    solver
        .solve(matrix, preconditioner, rhs, &mut x, &mut workspace)
        .unwrap();

    (x, solver)
}

/// Full GMRES (restart at least the dimension) solves a non-symmetric system within `n`
/// iterations.
#[test]
fn full_gmres_solves_a_nonsymmetric_system() {
    let matrix = convection_diffusion(30, 0.6);
    let rhs = rhs(30);
    let (x, solver) = solve(&matrix, &Identity, &rhs, 30, Criteria::relative(1e-12));

    assert!(solver.is_converged());
    assert!(solver.stats().iterations <= 30);
    assert_eq!(solver.cycles(), 1);
    assert_all_close(&x, &matrix.solve(&rhs), 1e-9);
}

/// Restarted GMRES needs several cycles but reaches the same solution.
#[test]
fn restarted_gmres_converges() {
    let matrix = convection_diffusion(40, 0.3);
    let rhs = rhs(40);
    let (x, solver) = solve(&matrix, &Identity, &rhs, 8, Criteria::relative(1e-10));

    assert!(solver.is_converged());
    assert!(solver.cycles() > 1);
    assert_all_close(&x, &matrix.solve(&rhs), 1e-7);
}

/// Jacobi preconditioning on a badly scaled matrix reduces the iterations and keeps the
/// solution.
#[test]
fn right_preconditioning_helps() {
    let scale = |i: usize| 1.0 + 20.0 * f64::from(u8::try_from(i % 4).unwrap());
    let base = convection_diffusion(30, 0.4);
    let matrix = Dense::from_fn(30, |i, j| base.get(i, j) * scale(i));
    let rhs = rhs(30);
    let mut diagonal = vec![0.0; 30];
    let jacobi = Jacobi::new(&matrix, &mut diagonal).unwrap();
    let (x, preconditioned) = solve(&matrix, &jacobi, &rhs, 10, Criteria::relative(1e-11));
    let (_, plain) = solve(&matrix, &Identity, &rhs, 10, Criteria::relative(1e-11));

    assert!(preconditioned.is_converged());
    assert!(preconditioned.stats().iterations < plain.stats().iterations);
    assert_all_close(&x, &matrix.solve(&rhs), 1e-8);
}

/// A solve sliced into single work units gives bit-identical iterates.
#[test]
fn resumed_solve_is_bit_identical() {
    let matrix = convection_diffusion(25, 0.5);
    let rhs = rhs(25);
    let (reference, _) = solve(&matrix, &Identity, &rhs, 6, Criteria::relative(1e-11));
    let mut x = vec![0.0; 25];
    let mut buffer = vec![0.0; GmresWorkspace::<f64>::required_len(25, 6, 0)];
    let mut workspace = GmresWorkspace::for_operator(&mut buffer, &matrix, 6).unwrap();
    let mut solver = Gmres::new(Criteria::relative(1e-11)).unwrap();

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

/// An iteration limit completes the solve; a zero right-hand side converges at once;
/// invalid restart lengths, workspaces and tolerances are rejected; a zero budget does
/// nothing.
#[test]
fn limits_and_invalid_inputs() {
    let matrix = convection_diffusion(20, 0.5);
    let (_, limited) = solve(
        &matrix,
        &Identity,
        &rhs(20),
        4,
        Criteria::relative(1e-14).with_max_iterations(6),
    );
    let (zero, trivial) = solve(&matrix, &Identity, &[0.0; 20], 4, Criteria::relative(1e-12));
    let mut buffer = vec![0.0; GmresWorkspace::<f64>::required_len(20, 4, 0)];

    assert_eq!(limited.stats().iterations, 6);
    assert!(!limited.is_converged());
    assert!(trivial.is_converged());
    assert!(zero.iter().all(|&value| value == 0.0));
    assert!(GmresWorkspace::for_operator(&mut buffer, &matrix, 0).is_err());
    assert!(GmresWorkspace::for_operator(&mut buffer[..100], &matrix, 4).is_err());
    assert!(Gmres::new(Criteria::relative(f64::NAN)).is_err());

    let mut x = vec![0.0; 20];
    let mut workspace = GmresWorkspace::for_operator(&mut buffer, &matrix, 4).unwrap();
    let mut solver = Gmres::new(Criteria::relative(1e-12)).unwrap();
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
/// iterate, bit for bit, as an uninterrupted one. A solve restored inside a cycle refuses a
/// workspace whose restart length is too short for it.
#[cfg(feature = "serde")]
#[test]
fn a_checkpointed_solve_continues_bit_identically() {
    let matrix = convection_diffusion(25, 0.5);
    let rhs = rhs(25);
    let (reference, reference_solver) =
        solve(&matrix, &Identity, &rhs, 6, Criteria::relative(1e-11));
    let mut x = vec![0.0; 25];
    let mut buffer = vec![0.0; GmresWorkspace::<f64>::required_len(25, 6, 0)];
    let mut workspace = GmresWorkspace::for_operator(&mut buffer, &matrix, 6).unwrap();
    let mut solver = Gmres::new(Criteria::relative(1e-11)).unwrap();
    let mut inside_cycle = None;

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

        if solver.phase == super::Phase::Inner(4) {
            inside_cycle = Some(solver);
        }

        if progress.is_finished() {
            break;
        }
    }

    assert_eq!(x, reference);
    assert_eq!(solver, reference_solver);

    let mut short = vec![0.0; GmresWorkspace::<f64>::required_len(25, 3, 0)];
    let mut short = GmresWorkspace::for_operator(&mut short, &matrix, 3).unwrap();
    let result = inside_cycle
        .expect("the solve reaches a fifth basis vector")
        .advance(
            &matrix,
            &Identity,
            &rhs,
            &mut x,
            &mut short,
            &mut Budget::WorkUnits(1),
        );

    assert!(result.is_err());
}
