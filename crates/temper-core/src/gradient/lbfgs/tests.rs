//! Tests of the L-BFGS minimizer: convergence, bounds, budgets and failure modes.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::{Budget, StopReason};

use super::{Lbfgs, LbfgsConfig};
use crate::gradient::testing::{Bowl, Rosenbrock};
use crate::gradient::{Bounds, Differentiable, Error};

/// Runs a fresh solver on `function` from `start` with an unlimited budget.
fn minimize<P: Differentiable<f64>>(
    function: &P,
    config: LbfgsConfig<f64>,
    start: &[f64],
) -> (Vec<f64>, Lbfgs<f64>, StopReason) {
    let mut solver = Lbfgs::new(config).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(function)];
    let mut x = start.to_vec();
    let progress = solver
        .advance(
            function,
            &mut x,
            &mut workspace,
            &mut Budget::Evaluations(u32::MAX),
        )
        .unwrap();

    (x, solver, progress.stop)
}

/// L-BFGS finds the minimum of the chained Rosenbrock function in ten unknowns.
#[test]
fn rosenbrock_converges() {
    let function = Rosenbrock::new(10);
    let start = [-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0];

    let (x, solver, stop) = minimize(&function, LbfgsConfig::new(1e-8), &start);

    assert_eq!(stop, StopReason::Converged);
    assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-6), "{x:?}");
    assert!(solver.stats().iterations < 200, "{:?}", solver.stats());
}

/// On a badly scaled quadratic the curvature memory pays off: far fewer iterations than
/// unknowns times condition number, and the exact minimizer.
#[test]
fn quadratic_converges_fast() {
    let weights: Vec<f64> = (0..20).map(|i| 1.0 + f64::from(i) * 50.0).collect();
    let center: Vec<f64> = (0..20).map(|i| f64::from(i) * 0.1 - 1.0).collect();
    let function = Bowl {
        weights: &weights,
        center: &center,
    };

    let (x, solver, stop) = minimize(&function, LbfgsConfig::new(1e-10), &[0.0; 20]);

    assert_eq!(stop, StopReason::Converged);
    assert!(x.iter().zip(&center).all(|(a, b)| (a - b).abs() < 1e-9));
    assert!(solver.stats().iterations < 80, "{:?}", solver.stats());
}

/// With bounds the minimizer stops on the box at the projected stationary point.
#[test]
fn bounds_hold_and_bind() {
    let weights = [1.0, 2.0, 3.0];
    let center = [2.0, -2.0, 0.5];
    let function = Bowl {
        weights: &weights,
        center: &center,
    };
    let bounds = Bounds::new(&[-1.0, -1.0, -1.0], &[1.0, 1.0, 1.0]).unwrap();
    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&function)];
    let mut x = [5.0, 0.0, 0.0];

    let progress = solver
        .advance_bounded(
            &function,
            &bounds,
            &mut x,
            &mut workspace,
            &mut Budget::Steps(100),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::Converged);
    assert_eq!(x[0], 1.0);
    assert_eq!(x[1], -1.0);
    assert!((x[2] - 0.5).abs() < 1e-12);
}

/// Slicing the budget into single evaluations gives bit-identical iterates.
#[test]
fn budget_slicing_does_not_change_the_result() {
    let function = Rosenbrock::new(6);
    let start = [-1.0, 0.5, 0.0, 1.5, -0.5, 2.0];
    let (whole, reference, _) = minimize(&function, LbfgsConfig::new(1e-9), &start);

    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-9)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&function)];
    let mut x = start.to_vec();
    let mut calls = 0;

    loop {
        calls += 1;
        let progress = solver
            .advance(&function, &mut x, &mut workspace, &mut Budget::WorkUnits(1))
            .unwrap();

        assert!(progress.spent.work_units <= 1);

        if progress.is_finished() {
            break;
        }
    }

    assert_eq!(x, whole);
    assert_eq!(solver.stats(), reference.stats());
    assert!(calls > 10);
}

/// A step budget limits accepted iterations and is never overdrawn.
#[test]
fn step_budget_counts_iterations() {
    let function = Rosenbrock::new(4);
    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&function)];
    let mut x = [-1.0; 4];
    let mut budget = Budget::Steps(3);

    let progress = solver
        .advance(&function, &mut x, &mut workspace, &mut budget)
        .unwrap();

    assert_eq!(progress.stop, StopReason::BudgetExhausted);
    assert_eq!(progress.spent.steps, 3);
    assert_eq!(budget, Budget::Steps(0));
    assert!(solver.stats().iterations <= 3);
}

/// The iteration limit ends the run with `Completed`.
#[test]
fn iteration_limit_completes() {
    let mut config = LbfgsConfig::new(0.0);
    config.max_iterations = 5;

    let (_, solver, stop) = minimize(&Rosenbrock::new(4), config, &[-1.0; 4]);

    assert_eq!(stop, StopReason::Completed);
    assert_eq!(solver.stats().iterations, 5);
}

/// A function that is undefined beyond a wall: trials there are rejected, not fatal.
struct Wall;

impl Differentiable<f64> for Wall {
    fn dim(&self) -> usize {
        1
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        if x[0] > 0.9 {
            f64::NAN
        } else {
            (x[0] - 0.8) * (x[0] - 0.8)
        }
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        gradient[0] = 2.0 * (x[0] - 0.8);
        self.value(x, scratch)
    }
}

/// Undefined trial points are halved away from.
#[test]
fn undefined_points_are_rejected() {
    let mut config = LbfgsConfig::new(1e-10);
    config.initial_step = 100.0;

    let (x, _, stop) = minimize(&Wall, config, &[-5.0]);

    assert_eq!(stop, StopReason::Converged);
    assert!((x[0] - 0.8).abs() < 1e-9);
}

/// Invalid configurations, starting points and workspaces are reported.
#[test]
fn invalid_input_is_reported() {
    let mut config = LbfgsConfig::new(1e-6);
    config.memory = 0;
    assert!(Lbfgs::<f64>::new(config).is_err());

    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-6)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&Wall)];
    let mut budget = Budget::Steps(10);

    assert_eq!(
        solver.advance(&Wall, &mut [2.0], &mut workspace, &mut budget),
        Err(Error::NonFinite)
    );

    solver.reset();
    assert!(matches!(
        solver.advance(&Wall, &mut [0.0], &mut workspace[..3], &mut budget),
        Err(Error::Core(crate::Error::WorkspaceTooSmall { .. }))
    ));
    assert!(matches!(
        solver.advance(&Wall, &mut [0.0, 0.0], &mut workspace, &mut budget),
        Err(Error::DimensionMismatch { .. })
    ));
}

/// A function that always increases along every direction cannot be minimized.
struct Uphill;

impl Differentiable<f64> for Uphill {
    fn dim(&self) -> usize {
        1
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        x[0].abs() + 1.0 + if x[0] == 0.0 { 0.0 } else { 1.0 }
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        gradient[0] = 1.0;
        self.value(x, scratch)
    }
}

/// A gradient that lies about descent ends in `LineSearchFailed`.
#[test]
fn lying_gradient_fails_the_search() {
    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; solver.workspace_len(&Uphill)];

    let outcome = solver.advance(
        &Uphill,
        &mut [0.0],
        &mut workspace,
        &mut Budget::Steps(1000),
    );

    assert_eq!(outcome, Err(Error::LineSearchFailed));
}

/// Single precision converges on the Rosenbrock valley too, to a looser tolerance.
#[test]
fn single_precision() {
    /// The two-dimensional Rosenbrock function in `f32`.
    struct Rosenbrock32;

    impl Differentiable<f32> for Rosenbrock32 {
        fn dim(&self) -> usize {
            2
        }

        fn value(&self, x: &[f32], _scratch: &mut [f32]) -> f32 {
            let valley = x[1] - x[0] * x[0];
            100.0 * valley * valley + (1.0 - x[0]) * (1.0 - x[0])
        }

        fn gradient(&self, x: &[f32], gradient: &mut [f32], scratch: &mut [f32]) -> f32 {
            let valley = x[1] - x[0] * x[0];
            gradient[0] = -400.0 * x[0] * valley - 2.0 * (1.0 - x[0]);
            gradient[1] = 200.0 * valley;
            self.value(x, scratch)
        }
    }

    let mut solver = Lbfgs::new(LbfgsConfig::new(1e-3_f32)).unwrap();
    let mut workspace = vec![0.0_f32; solver.workspace_len(&Rosenbrock32)];
    let mut x = [-1.2_f32, 1.0];

    let progress = solver
        .advance(
            &Rosenbrock32,
            &mut x,
            &mut workspace,
            &mut Budget::Evaluations(5000),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::Converged, "{:?}", solver.stats());
    assert!(
        (x[0] - 1.0).abs() < 1e-2 && (x[1] - 1.0).abs() < 2e-2,
        "{x:?}"
    );
}
