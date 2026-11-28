//! Tests of the Newton solver on hand-solvable objectives and on an elastic bar.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::Error;
use crate::boundary::DofMask;
use crate::material::LinearIsotropic;
use crate::mesh::MeshView;
use crate::operator::{JacobianAction, ResidualOperator};
use tempering_core::{Budget, StopReason, Work};

use super::{Newton, NewtonConfig, Preconditioning};
use crate::dynamics::material::StableNeoHookean;
use crate::dynamics::testing::{Separable, assert_all_close, bar, flatten, springs};
use crate::dynamics::{ElasticBody, Objective, StaticProblem, gravity_load, lumped_mass};

/// A budget no test exhausts.
const AMPLE: Budget = Budget::WorkUnits(1_000_000);

/// `x - ln x`, defined for positive `x` only, with its minimum at one.
const BARRIER: Separable = Separable {
    dim: 1,
    value: |x| (x > 0.0).then(|| x - x.ln()),
    slope: |x| 1.0 - 1.0 / x,
    curvature: |x| 1.0 / (x * x),
};

/// The double well `(x^2 - 1)^2 / 4`: minima at plus and minus one, negative curvature
/// between `-1/sqrt(3)` and `1/sqrt(3)`.
const DOUBLE_WELL: Separable = Separable {
    dim: 2,
    value: |x| Some(0.25 * (x * x - 1.0) * (x * x - 1.0)),
    slope: |x| x * (x * x - 1.0),
    curvature: |x| 3.0 * x * x - 1.0,
};

/// Minimizes `problem` from `x` without constraints and with an ample budget. Returns the
/// solver and why it stopped.
fn minimize(
    problem: &impl Objective<f64>,
    config: NewtonConfig<f64>,
    x: &mut [f64],
) -> Result<(Newton<f64>, StopReason), Error> {
    minimize_sliced(problem, config, x, u64::MAX).map(|(newton, stop, _)| (newton, stop))
}

/// Minimizes `problem` from `x` without constraints, handing the solver `slice` work units
/// per call. Returns the solver, why it stopped and the total cost.
fn minimize_sliced(
    problem: &impl Objective<f64>,
    config: NewtonConfig<f64>,
    x: &mut [f64],
    slice: u64,
) -> Result<(Newton<f64>, StopReason, Work), Error> {
    let free = vec![false; x.len()];
    let mut workspace = vec![0.0; Newton::<f64>::workspace_len(problem)];
    let mut newton = Newton::new(config)?;
    let mut total = Work::ZERO;

    loop {
        let mut budget = Budget::WorkUnits(slice);
        let progress =
            newton.advance(problem, DofMask::new(&free), x, &mut workspace, &mut budget)?;
        total = total.saturating_add(progress.spent);
        assert_eq!(progress.spent.work_units, slice - budget.remaining());

        if progress.stop != StopReason::BudgetExhausted {
            return Ok((newton, progress.stop, total));
        }
    }
}

/// A clamped bar under its own weight: mesh, clamp flags and load.
struct Hanging {
    /// Rest positions of the nodes.
    nodes: Vec<[f64; 3]>,
    /// The tetrahedra.
    cells: Vec<[u32; 4]>,
    /// `true` for the degrees of freedom of the nodes at `x = 0`.
    clamped: Vec<bool>,
    /// The weight of every degree of freedom.
    load: Vec<f64>,
}

impl Hanging {
    /// Builds a bar of three unit cubes, clamped at one end, with gravity along `-y`.
    fn new() -> Self {
        let (nodes, cells) = bar(3);
        let clamped = nodes.iter().flat_map(|node| [node[0] == 0.0; 3]).collect();
        let mut mass = vec![0.0; nodes.len() * 3];
        let mut load = vec![0.0; nodes.len() * 3];
        lumped_mass(&MeshView::new(&nodes, &cells).unwrap(), 1.0, &mut mass).unwrap();
        gravity_load(&mass, [0.0, -2.0, 0.0], &mut load).unwrap();

        Self {
            nodes,
            cells,
            clamped,
            load,
        }
    }

    /// Solves for the deformed shape, handing the solver `slice` work units per call.
    /// Returns the positions, the solver and the total cost.
    fn solve(&self, slice: u64) -> (Vec<f64>, Newton<f64>, Work) {
        let material =
            StableNeoHookean::new(&LinearIsotropic::from_young_poisson(60.0, 0.3).unwrap())
                .unwrap();
        let body = ElasticBody::new(MeshView::new(&self.nodes, &self.cells).unwrap(), material);
        let problem = StaticProblem::new(body, &self.load).unwrap();
        let mut x = flatten(&self.nodes);
        let mut workspace = vec![0.0; Newton::<f64>::workspace_len(&problem)];
        let mut newton = Newton::new(NewtonConfig::new(1e-9)).unwrap();
        let mut total = Work::ZERO;

        loop {
            let progress = newton
                .advance(
                    &problem,
                    DofMask::new(&self.clamped),
                    &mut x,
                    &mut workspace,
                    &mut Budget::WorkUnits(slice),
                )
                .unwrap();
            total = total.saturating_add(progress.spent);
            assert!(progress.spent.work_units <= slice);

            if progress.stop != StopReason::BudgetExhausted {
                assert_eq!(progress.stop, StopReason::Converged);
                return (x, newton, total);
            }
        }
    }
}

/// A quadratic objective is minimized by one full step.
#[test]
fn quadratic_takes_one_full_step() {
    let mut x = [2.0, -3.0, 0.5];
    let (newton, stop) = minimize(&springs(3), NewtonConfig::new(1e-10), &mut x).unwrap();

    assert_eq!(stop, StopReason::Converged);
    assert_eq!(newton.stats().iterations, 1);
    assert!((newton.stats().step_length - 1.0).abs() < f64::EPSILON);
    assert_all_close(&x, &[0.0; 3], 1e-12);
}

/// A step that leaves the domain of the objective is halved until it is admissible.
#[test]
fn line_search_backs_off_from_inadmissible_points() {
    let mut config = NewtonConfig::new(1e-10);
    config.max_iterations = 1;
    let mut x = [3.0];
    let (newton, stop) = minimize(&BARRIER, config, &mut x).unwrap();

    assert_eq!(stop, StopReason::Completed);
    assert!((newton.stats().step_length - 0.25).abs() < f64::EPSILON);
    assert!((x[0] - 1.5).abs() < 1e-9, "{x:?}");

    let (newton, stop) = minimize(&BARRIER, NewtonConfig::new(1e-10), &mut x).unwrap();
    assert_eq!(stop, StopReason::Converged);
    assert!((x[0] - 1.0).abs() < 1e-9);
    assert!(newton.stats().residual <= 1e-10);
}

/// Where the Hessian is indefinite the solver falls back to a descent direction and still
/// reaches a minimum.
#[test]
fn negative_curvature_is_survived() {
    let mut x = [0.1, -0.2];
    let (_, stop) = minimize(&DOUBLE_WELL, NewtonConfig::new(1e-10), &mut x).unwrap();

    assert_eq!(stop, StopReason::Converged);
    assert_all_close(&x, &[1.0, -1.0], 1e-8);
}

/// The reported cost matches the budget spent, and the result is independent of slicing,
/// also when the linear solve meets negative curvature.
#[test]
fn negative_curvature_is_accounted_for() {
    let config = NewtonConfig::new(1e-10);
    let mut reference = [0.1, -0.2];
    let (_, _, cost) = minimize_sliced(&DOUBLE_WELL, config, &mut reference, u64::MAX).unwrap();

    for slice in [1, 3] {
        let mut x = [0.1, -0.2];
        let (_, stop, total) = minimize_sliced(&DOUBLE_WELL, config, &mut x, slice).unwrap();

        assert_eq!(stop, StopReason::Converged);
        assert_eq!(total, cost);
        assert!(
            x.iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

/// An objective whose gradient points uphill makes the line search fail.
#[test]
fn inconsistent_gradient_fails_the_line_search() {
    let uphill = Separable {
        slope: |x| -x,
        ..springs(1)
    };
    let mut x = [1.0];

    assert_eq!(
        minimize(&uphill, NewtonConfig::new(1e-10), &mut x).err(),
        Some(Error::LineSearchFailed)
    );
}

/// The bar sags under its weight, the clamp holds, and the result is an equilibrium.
#[test]
fn hanging_bar_reaches_equilibrium() {
    let hanging = Hanging::new();
    let (x, newton, _) = hanging.solve(u64::MAX);
    let rest = flatten(&hanging.nodes);
    let stats = newton.stats();

    assert!(stats.residual <= 1e-9 && stats.initial_residual > 0.1);
    assert!(stats.iterations >= 2 && stats.linear_iterations > stats.iterations);

    for (index, (&position, &start)) in x.iter().zip(&rest).enumerate() {
        if hanging.clamped[index] {
            assert_eq!(position.to_bits(), start.to_bits());
        }
    }

    let tip = x.len() - 2;
    assert!(x[tip] < rest[tip] - 0.05, "tip moved to {}", x[tip]);

    let mesh = MeshView::new(&hanging.nodes, &hanging.cells).unwrap();
    let material =
        StableNeoHookean::new(&LinearIsotropic::from_young_poisson(60.0, 0.3).unwrap()).unwrap();
    let body = ElasticBody::new(mesh, material);
    let mut force = vec![0.0; x.len()];
    body.residual(&x, &mut force, &mut []).unwrap();

    for (index, (&internal, &weight)) in force.iter().zip(&hanging.load).enumerate() {
        assert!(hanging.clamped[index] || (internal - weight).abs() < 1e-9);
    }
}

/// The result and the total cost do not depend on how the budget is sliced.
#[test]
fn budget_slicing_does_not_change_the_result() {
    let hanging = Hanging::new();
    let (reference, newton, cost) = hanging.solve(u64::MAX);

    for slice in [1, 2, 7] {
        let (x, sliced, total) = hanging.solve(slice);

        assert!(
            x.iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(sliced.stats(), newton.stats());
        assert_eq!(total, cost);
    }
}

/// A finished solve does no further work until it is reset.
#[test]
fn finished_solve_is_idle_until_reset() {
    let mut x = [2.0];
    let problem = springs(1);
    let mut workspace = [0.0; 9];
    let mut newton = Newton::new(NewtonConfig::new(1e-10)).unwrap();
    let mut advance = |newton: &mut Newton<f64>, x: &mut [f64]| {
        newton
            .advance(
                &problem,
                DofMask::new(&[false]),
                x,
                &mut workspace,
                &mut AMPLE.clone(),
            )
            .unwrap()
    };

    assert!(advance(&mut newton, &mut x).spent.work_units > 0);
    x[0] = 5.0;
    assert_eq!(advance(&mut newton, &mut x).spent, Work::ZERO);
    assert!((x[0] - 5.0).abs() < f64::EPSILON);

    newton.reset();
    assert_eq!(advance(&mut newton, &mut x).stop, StopReason::Converged);
    assert!(x[0].abs() < 1e-12);
}

/// Invalid parameters, short workspaces and mismatched slices are rejected.
#[test]
fn invalid_input_is_rejected() {
    let invalid = Error::Core(tempering_core::Error::InvalidParameter);
    let mut config = NewtonConfig::new(-1.0);
    assert_eq!(Newton::new(config).err(), Some(invalid));
    config = NewtonConfig::new(1e-8);
    config.sufficient_decrease = 1.0;
    assert_eq!(Newton::new(config).err(), Some(invalid));

    let problem = springs(2);
    let mut newton = Newton::new(NewtonConfig::new(1e-8)).unwrap();
    let mut budget = AMPLE;
    let free = DofMask::new(&[false; 2]);

    assert!(matches!(
        newton.advance(&problem, free, &mut [0.0; 2], &mut [0.0; 17], &mut budget),
        Err(Error::Core(tempering_core::Error::WorkspaceTooSmall { .. }))
    ));
    assert!(matches!(
        newton.advance(&problem, free, &mut [0.0; 3], &mut [0.0; 18], &mut budget),
        Err(Error::DimensionMismatch { .. })
    ));
}

/// The quadratic `sum_i 10^i * x_i^2 / 2`: a diagonal Hessian with entries a factor of
/// ten apart.
struct Scaled;

impl Scaled {
    /// Number of unknowns.
    const DIM: usize = 6;

    /// Returns the stiffness of unknown `index`.
    fn stiffness(index: usize) -> f64 {
        10.0_f64.powi(i32::try_from(index).unwrap())
    }
}

impl ResidualOperator<f64> for Scaled {
    fn dim(&self) -> usize {
        Self::DIM
    }

    fn residual(&self, x: &[f64], out: &mut [f64], _scratch: &mut [f64]) -> Result<(), Error> {
        for (index, (entry, &position)) in out.iter_mut().zip(x).enumerate() {
            *entry = Self::stiffness(index) * position;
        }

        Ok(())
    }
}

impl JacobianAction<f64> for Scaled {
    fn apply_jacobian(
        &self,
        _x: &[f64],
        direction: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), Error> {
        self.residual(direction, out, scratch)
    }
}

impl Objective<f64> for Scaled {
    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> Result<f64, Error> {
        Ok(x.iter()
            .enumerate()
            .map(|(index, position)| 0.5 * Self::stiffness(index) * position * position)
            .sum())
    }

    fn hessian_diagonal(
        &self,
        _x: &[f64],
        out: &mut [f64],
        _scratch: &mut [f64],
    ) -> Result<(), Error> {
        for (index, entry) in out.iter_mut().enumerate() {
            *entry = Self::stiffness(index);
        }

        Ok(())
    }
}

/// Jacobi preconditioning reaches the same minimum as plain conjugate gradients. On a
/// diagonal Hessian it needs one inner iteration where the plain method needs one per
/// distinct entry.
#[test]
fn jacobi_preconditioning_saves_inner_iterations() {
    let solve = |preconditioning| {
        let config = NewtonConfig {
            preconditioning,
            ..NewtonConfig::new(1e-9)
        };
        let mut x = [1.0; Scaled::DIM];
        let (newton, stop) = minimize(&Scaled, config, &mut x).unwrap();

        assert_eq!(stop, StopReason::Converged);
        assert_all_close(&x, &[0.0; Scaled::DIM], 1e-9);

        newton.stats().linear_iterations
    };

    assert_eq!(solve(Preconditioning::Jacobi), 1);
    assert!(solve(Preconditioning::None) >= 5);
}

/// Without preconditioning the hanging bar reaches the same equilibrium.
#[test]
fn preconditioning_does_not_change_the_equilibrium() {
    let hanging = Hanging::new();
    let (reference, _, _) = hanging.solve(u64::MAX);
    let material =
        StableNeoHookean::new(&LinearIsotropic::from_young_poisson(60.0, 0.3).unwrap()).unwrap();
    let body = ElasticBody::new(
        MeshView::new(&hanging.nodes, &hanging.cells).unwrap(),
        material,
    );
    let problem = StaticProblem::new(body, &hanging.load).unwrap();
    let config = NewtonConfig {
        preconditioning: Preconditioning::None,
        ..NewtonConfig::new(1e-9)
    };
    let mut x = flatten(&hanging.nodes);
    let mut workspace = vec![0.0; Newton::<f64>::workspace_len(&problem)];
    let progress = Newton::new(config)
        .unwrap()
        .advance(
            &problem,
            DofMask::new(&hanging.clamped),
            &mut x,
            &mut workspace,
            &mut AMPLE.clone(),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::Converged);
    assert_all_close(&x, &reference, 1e-8);
}
