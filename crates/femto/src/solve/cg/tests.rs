//! Tests of the conjugate gradient solver against dense reference solutions.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::Error;
use crate::boundary::DofMask;
use crate::mesh::MeshView;
use crate::operator::{Constrained, LinearOperator};
use proptest::prelude::*;
use tempering_core::{Budget, StopReason, Work};

use super::{ConjugateGradient, Criteria};
use crate::solve::matrix_free::Diffusion;
use crate::solve::preconditioner::{Identity, Jacobi, Preconditioner};
use crate::solve::testing::{Dense, assert_all_close, assert_close, unit_square};
use crate::solve::{Diagonal, Workspace};

/// The second-difference matrix of size `n`, scaled row and column `i` by `scale(i)`.
fn scaled_laplacian(n: usize, scale: impl Fn(usize) -> f64) -> Dense {
    Dense::from_fn(n, |i, j| {
        let stencil = match i.abs_diff(j) {
            0 => 2.0,
            1 => -1.0,
            _ => 0.0,
        };

        stencil * scale(i) * scale(j)
    })
}

/// A right-hand side without special structure.
fn rhs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| f64::from(u32::try_from(i % 7).unwrap()) - 2.5)
        .collect()
}

/// Returns a relative tolerance with an iteration limit far above what the SPD systems of
/// these tests need, so a broken operator fails the test instead of iterating forever.
fn criteria(tolerance: f64) -> Criteria<f64> {
    Criteria::relative(tolerance).with_max_iterations(10_000)
}

/// Solves to convergence and returns the solution and the solver.
fn solve<A, M>(
    operator: &A,
    preconditioner: &M,
    rhs: &[f64],
    tolerance: f64,
) -> (Vec<f64>, ConjugateGradient<f64>)
where
    A: LinearOperator<f64>,
    M: Preconditioner<f64>,
{
    let mut buffer =
        vec![
            f64::NAN;
            Workspace::<f64>::required_len(operator.dim(), true, operator.scratch_len())
        ];
    let mut workspace = Workspace::for_solve(&mut buffer, operator, preconditioner).unwrap();
    let mut solver = ConjugateGradient::new(criteria(tolerance)).unwrap();
    let mut x = vec![0.0; operator.dim()];

    let stop = solver
        .solve(operator, preconditioner, rhs, &mut x, &mut workspace)
        .unwrap();

    assert_eq!(stop, StopReason::Converged);
    assert!(solver.is_converged());

    (x, solver)
}

/// Plain CG reproduces the dense solve of a small SPD system.
#[test]
fn cg_matches_the_dense_reference() {
    let matrix = scaled_laplacian(12, |_| 1.0);
    let rhs = rhs(12);

    let (x, solver) = solve(&matrix, &Identity, &rhs, 1e-13);

    assert_all_close(&x, &matrix.solve(&rhs), 1e-10);
    assert!(
        solver.stats().iterations <= 12,
        "CG terminates in at most n steps"
    );
    assert!(solver.stats().relative_residual() <= 1e-13);
}

/// Jacobi-PCG reproduces the dense solve and needs far fewer iterations than plain CG on a
/// badly scaled system.
#[test]
fn jacobi_repairs_bad_scaling() {
    let matrix = scaled_laplacian(40, |i| if i % 2 == 0 { 1.0 } else { 1e3 });
    let rhs = rhs(40);
    let mut storage = vec![0.0; 40];
    let jacobi = Jacobi::new(&matrix, &mut storage).unwrap();

    let (plain, plain_solver) = solve(&matrix, &Identity, &rhs, 1e-10);
    let (preconditioned, jacobi_solver) = solve(&matrix, &jacobi, &rhs, 1e-10);
    let reference = matrix.solve(&rhs);

    assert_all_close(&preconditioned, &reference, 1e-6);
    assert_all_close(&plain, &reference, 1e-3);
    assert!(jacobi_solver.stats().iterations <= 40);
    assert!(plain_solver.stats().iterations > jacobi_solver.stats().iterations);
}

/// The true residual agrees with the residual the solver reports.
#[test]
fn reported_residual_is_the_true_residual() {
    let matrix = scaled_laplacian(20, |_| 1.0);
    let rhs = rhs(20);

    let (x, solver) = solve(&matrix, &Identity, &rhs, 1e-8);
    let mut product = vec![0.0; 20];
    matrix.apply(&x, &mut product, &mut []).unwrap();
    let true_residual = rhs
        .iter()
        .zip(&product)
        .map(|(b, p)| (b - p).powi(2))
        .sum::<f64>()
        .sqrt();

    assert_close(true_residual, solver.stats().residual, 1e-12);
    assert!(solver.stats().initial_residual > solver.stats().residual);
}

/// A solve cut into single work units takes the same path as an uninterrupted one, bit
/// for bit, and never overdraws its budget.
#[test]
fn slicing_the_budget_does_not_change_the_result() {
    let matrix = scaled_laplacian(30, |i| 1.0 + f64::from(u32::try_from(i).unwrap()));
    let rhs = rhs(30);
    let mut storage = vec![0.0; 30];
    let jacobi = Jacobi::new(&matrix, &mut storage).unwrap();
    let (reference, reference_solver) = solve(&matrix, &jacobi, &rhs, 1e-12);

    let mut buffer = vec![0.0; 120];
    let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &jacobi).unwrap();
    let mut solver = ConjugateGradient::new(Criteria::relative(1e-12)).unwrap();
    let mut x = vec![0.0; 30];
    let mut calls = 0_u32;
    let mut total = Work::ZERO;

    let stop = loop {
        let mut budget = Budget::WorkUnits(1);
        let progress = solver
            .advance(&matrix, &jacobi, &rhs, &mut x, &mut workspace, &mut budget)
            .unwrap();
        calls += 1;
        total = total.saturating_add(progress.spent);

        assert!(progress.spent.work_units <= 1);
        assert_eq!(budget.remaining(), 1 - progress.spent.work_units);

        if progress.is_finished() {
            break progress.stop;
        }
    };

    assert_eq!(stop, StopReason::Converged);
    assert_eq!(
        x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(solver.stats(), reference_solver.stats());
    assert_eq!(
        total,
        Work::new(
            solver.stats().iterations,
            solver.stats().iterations + 1,
            u64::from(solver.stats().iterations) + 1
        )
    );
    assert!(calls > solver.stats().iterations);
}

/// A solve written to a checkpoint and read back after every work unit converges to the
/// same iterate, bit for bit, as an uninterrupted one. The workspace is the caller's and is
/// kept as it is.
#[cfg(feature = "serde")]
#[test]
fn a_checkpointed_solve_continues_bit_identically() {
    let matrix = scaled_laplacian(30, |i| 1.0 + f64::from(u32::try_from(i).unwrap()));
    let rhs = rhs(30);
    let mut storage = vec![0.0; 30];
    let jacobi = Jacobi::new(&matrix, &mut storage).unwrap();
    let (reference, reference_solver) = solve(&matrix, &jacobi, &rhs, 1e-12);

    let mut buffer = vec![0.0; 120];
    let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &jacobi).unwrap();
    let mut solver = ConjugateGradient::new(criteria(1e-12)).unwrap();
    let mut x = vec![0.0; 30];

    loop {
        let progress = solver
            .advance(
                &matrix,
                &jacobi,
                &rhs,
                &mut x,
                &mut workspace,
                &mut Budget::WorkUnits(1),
            )
            .unwrap();
        let mut bytes = [0_u8; 128];
        let checkpoint = postcard::to_slice(&solver, &mut bytes).expect("a solver fits");
        solver = postcard::from_bytes(checkpoint).expect("a checkpoint reads back");

        if progress.is_finished() {
            break;
        }
    }

    assert_eq!(
        x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(solver, reference_solver);
}

/// An exhausted budget does no work, and a finished solve stays finished.
#[test]
fn budget_and_finished_states_are_respected() {
    let matrix = scaled_laplacian(6, |_| 1.0);
    let rhs = rhs(6);
    let mut buffer = vec![0.0; 18];
    let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &Identity).unwrap();
    let mut solver = ConjugateGradient::new(Criteria::relative(1e-12)).unwrap();
    let mut x = vec![0.0; 6];

    let mut empty = Budget::WorkUnits(0);
    let idle = solver
        .advance(&matrix, &Identity, &rhs, &mut x, &mut workspace, &mut empty)
        .unwrap();
    let mut steps = Budget::Steps(2);
    let partial = solver
        .advance(&matrix, &Identity, &rhs, &mut x, &mut workspace, &mut steps)
        .unwrap();
    solver
        .solve(&matrix, &Identity, &rhs, &mut x, &mut workspace)
        .unwrap();
    let mut plenty = Budget::WorkUnits(100);
    let again = solver
        .advance(
            &matrix,
            &Identity,
            &rhs,
            &mut x,
            &mut workspace,
            &mut plenty,
        )
        .unwrap();

    assert_eq!(
        (idle.spent, idle.stop),
        (Work::ZERO, StopReason::BudgetExhausted)
    );
    assert_eq!(
        (partial.spent, partial.stop),
        (Work::new(2, 3, 3), StopReason::BudgetExhausted)
    );
    assert_eq!(
        (again.spent, again.stop),
        (Work::ZERO, StopReason::Converged)
    );
    assert_eq!(plenty.remaining(), 100);
}

/// The iteration limit ends the solve with `Completed`, and `reset` allows a warm restart
/// from the current iterate.
#[test]
fn iteration_limit_completes_and_reset_restarts() {
    let matrix = scaled_laplacian(25, |_| 1.0);
    let rhs = rhs(25);
    let mut buffer = vec![0.0; 75];
    let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &Identity).unwrap();
    let criteria = Criteria::relative(1e-12).with_max_iterations(3);
    let mut solver = ConjugateGradient::new(criteria).unwrap();
    let mut x = vec![0.0; 25];

    let first = solver
        .solve(&matrix, &Identity, &rhs, &mut x, &mut workspace)
        .unwrap();
    let residual_after_first = solver.stats().residual;
    solver.reset();
    let second = solver
        .solve(&matrix, &Identity, &rhs, &mut x, &mut workspace)
        .unwrap();

    assert_eq!(
        (first, second),
        (StopReason::Completed, StopReason::Completed)
    );
    assert!(!solver.is_converged());
    assert_eq!(solver.stats().iterations, 3);
    assert_close(solver.stats().initial_residual, residual_after_first, 1e-12);
    assert_eq!(solver.criteria().max_iterations, 3);
}

/// A zero right-hand side with a zero guess, and an exact initial guess, converge without
/// an iteration.
#[test]
fn trivial_solves_converge_immediately() {
    let matrix = scaled_laplacian(5, |_| 1.0);
    let exact = [1.0, 2.0, 3.0, 4.0, 5.0];
    let mut rhs = [0.0; 5];
    matrix.apply(&exact, &mut rhs, &mut []).unwrap();
    let mut buffer = [0.0; 15];
    let mut workspace = Workspace::for_solve(&mut buffer, &matrix, &Identity).unwrap();
    let mut solver = ConjugateGradient::new(Criteria::relative(0.0).with_absolute(1e-14)).unwrap();
    let mut x = exact;

    let stop = solver
        .solve(&matrix, &Identity, &rhs, &mut x, &mut workspace)
        .unwrap();
    solver.reset();
    let mut zero = [0.0; 5];
    let zero_stop = solver
        .solve(&matrix, &Identity, &[0.0; 5], &mut zero, &mut workspace)
        .unwrap();

    assert_eq!(
        (stop, zero_stop),
        (StopReason::Converged, StopReason::Converged)
    );
    assert_eq!(solver.stats().iterations, 0);
    assert_all_close(&zero, &[0.0; 5], 0.0);
    assert_close(solver.stats().relative_residual(), 0.0, 0.0);
}

/// An indefinite operator, an indefinite preconditioner, invalid criteria and mismatched
/// shapes are all reported.
#[test]
fn invalid_problems_are_reported() {
    let indefinite = Dense::from_fn(2, |i, j| if i == j { [1.0, -1.0][i] } else { 0.0 });
    let spd = scaled_laplacian(2, |_| 1.0);
    let mut buffer = [0.0; 8];
    let mut solver = ConjugateGradient::new(Criteria::relative(1e-12)).unwrap();
    let mut x = [0.0; 2];

    let mut workspace = Workspace::for_solve(&mut buffer, &indefinite, &Identity).unwrap();
    let breakdown = solver.solve(&indefinite, &Identity, &[0.0, 1.0], &mut x, &mut workspace);
    solver.reset();
    let short_rhs = solver.solve(&spd, &Identity, &[1.0], &mut x, &mut workspace);
    let mut negative = [-1.0, -1.0];
    let bad_jacobi = Jacobi::from_diagonal(&mut negative);
    let mut small = [0.0; 6];
    let mut plain_workspace = Workspace::new(&mut small, 2, false, 0).unwrap();
    let mut diagonal = [2.0, 2.0];
    let jacobi = Jacobi::from_diagonal(&mut diagonal).unwrap();
    let missing_vector = solver.solve(&spd, &jacobi, &[1.0, 1.0], &mut x, &mut plain_workspace);

    assert_eq!(breakdown, Err(Error::NotPositiveDefinite));
    assert!(matches!(
        short_rhs,
        Err(Error::DimensionMismatch {
            expected: 2,
            provided: 1
        })
    ));
    assert_eq!(bad_jacobi.err(), Some(Error::NotPositiveDefinite));
    assert!(matches!(
        missing_vector,
        Err(Error::Core(tempering_core::Error::WorkspaceTooSmall { .. }))
    ));
    assert!(ConjugateGradient::new(Criteria::relative(-1.0)).is_err());
    assert!(ConjugateGradient::new(Criteria::relative(f64::NAN)).is_err());
    assert!(ConjugateGradient::new(Criteria::relative(0.1).with_absolute(-1.0)).is_err());
}

/// A Dirichlet problem on a mesh, solved matrix-free through the constrained operator with
/// Jacobi-PCG, reproduces the linear field its boundary values come from.
#[test]
fn constrained_matrix_free_solve_reproduces_a_harmonic_field() {
    let (nodes, cells) = unit_square(6);
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let exact: Vec<f64> = nodes.iter().map(|[x, y]| 1.0 + 2.0 * x - 3.0 * y).collect();
    let flags: Vec<bool> = nodes
        .iter()
        .map(|[x, y]| {
            [*x, *y]
                .iter()
                .any(|c| c.abs() < 1e-12 || (c - 1.0).abs() < 1e-12)
        })
        .collect();
    let operator = Constrained::new(Diffusion::new(mesh, 1.0), DofMask::new(&flags)).unwrap();
    let mut scratch = vec![0.0; operator.rhs_scratch_len()];
    let mut rhs = vec![0.0; nodes.len()];
    operator
        .constrain_rhs(&exact, &mut rhs, &mut scratch)
        .unwrap();
    let mut storage = vec![0.0; nodes.len()];
    let jacobi = Jacobi::new(&operator, &mut storage).unwrap();

    let (x, solver) = solve(&operator, &jacobi, &rhs, 1e-13);
    let mut diagonal = vec![0.0; nodes.len()];
    operator.diagonal(&mut diagonal).unwrap();

    assert_all_close(&x, &exact, 1e-11);
    assert!(
        solver.stats().iterations <= 25,
        "one iteration per free node at most"
    );
    assert_close(diagonal[0], 1.0, 0.0);
}

proptest! {
    /// For random diagonally dominant SPD matrices and right-hand sides, Jacobi-PCG agrees
    /// with Gaussian elimination.
    #[test]
    fn pcg_agrees_with_gaussian_elimination(
        entries in prop::collection::vec(-1.0_f64..1.0, 36),
        rhs in prop::collection::vec(-10.0_f64..10.0, 6),
    ) {
        let matrix = Dense::from_fn(6, |i, j| {
            let symmetric = f64::midpoint(entries[i * 6 + j], entries[j * 6 + i]);

            if i == j { 7.0 + symmetric } else { symmetric }
        });
        let mut storage = vec![0.0; 6];
        let jacobi = Jacobi::new(&matrix, &mut storage).unwrap();

        let (x, solver) = solve(&matrix, &jacobi, &rhs, 1e-13);

        assert_all_close(&x, &matrix.solve(&rhs), 1e-10);
        prop_assert!(solver.stats().iterations <= 7);
    }
}
