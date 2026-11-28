//! The local-global time step of projective dynamics, under a budget.

#[cfg(test)]
mod tests;

use crate::solve::preconditioner::Jacobi;
use crate::solve::{ConjugateGradient, Criteria};
use crate::{Error, Scalar};
use tempering_core::{Budget, Work};

use crate::pd::constraint::{add, scale, sub};
use crate::pd::nodes::Buffers;
use crate::pd::system::SystemMatrix;
use crate::pd::{Constraints, Nodes, Vec3, Workspace};

/// One sweep over the constraints or one application of the global matrix.
const SWEEP: Work = Work::new(0, 1, 1);

/// Parameters of a [`Pd`] solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdConfig<S> {
    /// Local-global iterations per step. Each lowers the incremental potential; five to
    /// twenty are typical for games. At least one.
    pub iterations: u32,
    /// Conjugate gradient iterations per coordinate and global step, at most. The solve is
    /// warm-started from the previous iterate, so a few suffice. At least one.
    pub max_linear_iterations: u32,
    /// Residual norm at which a global solve stops early, in newtons: the global system is
    /// a force balance, so this bounds the force error each solve leaves.
    ///
    /// It is absolute on purpose. The right-hand side contains the stiff pin forces
    /// `w * target`, which are huge for a near-rigid pin, so a tolerance relative to it
    /// would accept force errors far above the weight of the body.
    pub force_tolerance: S,
    /// Gravitational acceleration, in metres per second squared.
    pub gravity: Vec3<S>,
    /// Velocity damping rate, in one per second, at most `1 / dt`.
    pub damping: S,
    /// Height of a horizontal ground (y up) that nodes cannot go below, or `None`.
    pub ground: Option<S>,
    /// Coulomb friction coefficient of the ground contact. Non-negative.
    pub friction: S,
}

impl<S: Scalar> PdConfig<S> {
    /// Ten iterations of at most ten conjugate gradient steps to a force residual of
    /// `1e-9` N, gravity of 9.81 m/s^2 along negative y, no damping, no ground.
    #[must_use]
    pub fn new() -> Self {
        Self {
            iterations: 10,
            max_linear_iterations: 10,
            force_tolerance: S::from_f64(1e-9),
            gravity: [S::ZERO, S::from_f64(-9.81), S::ZERO],
            damping: S::ZERO,
            ground: None,
            friction: S::ZERO,
        }
    }

    /// Returns `true` if every parameter is in its valid range.
    fn is_valid(&self) -> bool {
        self.iterations > 0
            && self.max_linear_iterations > 0
            && self.force_tolerance.is_finite()
            && self.force_tolerance >= S::ZERO
            && self.gravity.iter().all(|g| g.is_finite())
            && self.damping.is_finite()
            && self.damping >= S::ZERO
            && self.ground.is_none_or(Scalar::is_finite)
            && self.friction.is_finite()
            && self.friction >= S::ZERO
    }
}

impl<S: Scalar> Default for PdConfig<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// What one [`Pd::step`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepReport {
    /// Local-global iterations taken. Fewer than configured if the budget ran short; zero
    /// if it did not cover one, in which case the state is unchanged.
    pub iterations: u32,
    /// Conjugate gradient iterations, summed over coordinates and iterations.
    pub linear_iterations: u32,
    /// Work charged to the budget.
    pub spent: Work,
}

impl StepReport {
    /// Returns `true` if the step advanced time.
    #[must_use]
    pub const fn advanced(&self) -> bool {
        self.iterations > 0
    }
}

/// Projective dynamics (Bouaziz et al. 2014): implicit Euler by alternating projections.
///
/// Each step minimizes the [`IncrementalPotential`](crate::pd::IncrementalPotential) by
/// alternating two steps that are each cheap and robust:
///
/// ```mermaid
/// flowchart LR
///     I[inertial target s] --> L[local: project every constraint]
///     L --> G[global: solve L x = M s / h^2 + sum w A^T p, three coordinates]
///     G -->|iterations| L
///     G --> V[velocities, damping, ground contact]
/// ```
///
/// The global matrix is constant and the same for all three coordinates, and the local step
/// is embarrassingly parallel. Unlike Newton's method in `femto::dynamics`, no iteration can
/// fail or increase the energy, so the step is unconditionally stable, but it converges
/// only linearly: stiff materials need many iterations to stop looking soft.
///
/// # Budget
///
/// One sweep over the constraints, one conjugate gradient start and one conjugate gradient
/// iteration are each one work unit and one evaluation. A step first builds the Jacobi
/// preconditioner (one unit), then runs local-global iterations while the budget covers
/// the worst case of one more, `1 + 3 * (1 + max_linear_iterations)`. Every iteration taken
/// lowers the energy, so a short budget gives a softer-looking result, never a wrong
/// one. A budget that does not cover the preconditioner and one iteration leaves the state
/// unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pd<S> {
    /// Parameters of every step.
    config: PdConfig<S>,
}

impl<S: Scalar> Pd<S> {
    /// Creates a solver.
    ///
    /// # Errors
    ///
    /// Returns a wrapped [`InvalidParameter`](tempering_core::Error::InvalidParameter) if a
    /// count is zero or a parameter is not finite or out of range.
    pub fn new(config: PdConfig<S>) -> Result<Self, Error> {
        if !config.is_valid() {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self { config })
    }

    /// The parameters.
    #[must_use]
    pub const fn config(&self) -> &PdConfig<S> {
        &self.config
    }

    /// The worst-case work of one local-global iteration.
    #[must_use]
    pub fn iteration_cost(&self) -> Work {
        let linear = 3 * (1 + self.config.max_linear_iterations);

        Work::new(linear, 1 + linear, u64::from(1 + linear))
    }

    /// Advances the nodes by `dt` seconds.
    ///
    /// # Errors
    ///
    /// - A wrapped [`InvalidParameter`](tempering_core::Error::InvalidParameter) if `dt` is not
    ///   positive and finite or `damping * dt` exceeds one, or a weight is invalid.
    /// - [`Error::InvalidStructure`] if a constraint refers to a node that does not exist.
    /// - A wrapped workspace error if `workspace` was split for another node count.
    /// - [`Error::NotPositiveDefinite`] from the global solve, which positive masses rule
    ///   out unless a number overflows.
    pub fn step(
        &self,
        nodes: &mut Nodes<'_, S>,
        constraints: Constraints<'_, S>,
        workspace: &mut Workspace<'_, S>,
        dt: S,
        budget: &mut Budget,
    ) -> Result<StepReport, Error> {
        self.check(nodes, constraints, workspace, dt)?;

        let mut report = StepReport {
            iterations: 0,
            linear_iterations: 0,
            spent: Work::ZERO,
        };

        if !budget.can_afford(SWEEP.saturating_add(self.iteration_cost())) {
            return Ok(report);
        }

        let system = SystemMatrix {
            masses: nodes.masses,
            inverse_h_squared: S::ONE / (dt * dt),
            constraints,
        };
        let Workspace { diagonal, buffers } = workspace;
        let preconditioner = Jacobi::new(&system, diagonal)?;
        charge(budget, &mut report, SWEEP)?;

        self.predict(nodes, buffers, dt);

        while report.iterations < self.config.iterations && budget.can_afford(self.iteration_cost())
        {
            self.iterate(
                &system,
                &preconditioner,
                nodes,
                buffers,
                budget,
                &mut report,
            )?;
        }

        self.finish(nodes, buffers, dt);

        Ok(report)
    }

    /// Rejects inputs the step cannot integrate.
    fn check(
        &self,
        nodes: &Nodes<'_, S>,
        constraints: Constraints<'_, S>,
        workspace: &Workspace<'_, S>,
        dt: S,
    ) -> Result<(), Error> {
        constraints.validate(nodes.len())?;
        crate::ensure_len(nodes.len(), workspace.nodes())?;

        let valid = dt.is_finite() && dt > S::ZERO && self.config.damping * dt <= S::ONE;

        if !valid {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(())
    }

    /// Saves the start positions, sets the inertial target `s = x + dt v + dt^2 g`, and
    /// starts the iterate at `x + dt v`.
    ///
    /// The iterate deliberately leaves out the gravity term of `s`. A body at rest under
    /// gravity then starts every step at its previous, converged position, so global
    /// solves cut short by
    /// [`max_linear_iterations`](PdConfig::max_linear_iterations) only have a small
    /// residual left to remove. Starting from `s`, as the original method does, makes them
    /// undo the fall of `dt^2 g` each step. With a truncated solve, that biases the rest
    /// state measurably (0.15 % of the tip deflection in the `pd_cantilever` example).
    fn predict(&self, nodes: &mut Nodes<'_, S>, workspace: &mut Buffers<'_, S>, dt: S) {
        let fall = scale(self.config.gravity, dt * dt);

        for (((x, v), start), target) in nodes
            .positions
            .iter_mut()
            .zip(nodes.velocities.iter())
            .zip(workspace.start.iter_mut())
            .zip(workspace.inertial.iter_mut())
        {
            *start = *x;
            *x = add(*x, scale(*v, dt));
            *target = add(*x, fall);
        }
    }

    /// One local step and one global solve per coordinate.
    fn iterate(
        &self,
        system: &SystemMatrix<'_, S>,
        preconditioner: &Jacobi<'_, S>,
        nodes: &mut Nodes<'_, S>,
        workspace: &mut Buffers<'_, S>,
        budget: &mut Budget,
        report: &mut StepReport,
    ) -> Result<(), Error> {
        Self::assemble_rhs(system, nodes, workspace);
        charge(budget, report, SWEEP)?;

        for axis in 0..3 {
            self.solve_axis(
                system,
                preconditioner,
                nodes,
                workspace,
                axis,
                budget,
                report,
            )?;
        }

        report.iterations += 1;

        Ok(())
    }

    /// The local step: `rhs = M s / h^2 + sum w A^T P(A x)` at the current iterate.
    fn assemble_rhs(
        system: &SystemMatrix<'_, S>,
        nodes: &Nodes<'_, S>,
        workspace: &mut Buffers<'_, S>,
    ) {
        for ((rhs, &target), &mass) in workspace
            .rhs
            .iter_mut()
            .zip(workspace.inertial.iter())
            .zip(nodes.masses)
        {
            *rhs = scale(target, mass * system.inverse_h_squared);
        }

        system
            .constraints
            .add_projections(nodes.positions, workspace.rhs);
    }

    /// The global step for one coordinate, warm-started from the current iterate.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pieces are borrowed from different owners for the duration of one solve"
    )]
    fn solve_axis(
        &self,
        system: &SystemMatrix<'_, S>,
        preconditioner: &Jacobi<'_, S>,
        nodes: &mut Nodes<'_, S>,
        workspace: &mut Buffers<'_, S>,
        axis: usize,
        budget: &mut Budget,
        report: &mut StepReport,
    ) -> Result<(), Error> {
        for ((x, b), (position, rhs)) in workspace
            .coordinate
            .iter_mut()
            .zip(workspace.coordinate_rhs.iter_mut())
            .zip(nodes.positions.iter().zip(workspace.rhs.iter()))
        {
            *x = position[axis];
            *b = rhs[axis];
        }

        let criteria = Criteria::relative(S::ZERO)
            .with_absolute(self.config.force_tolerance)
            .with_max_iterations(self.config.max_linear_iterations);
        let mut solver = ConjugateGradient::new(criteria)?;
        let mut linear = crate::solve::Workspace::new(workspace.linear, nodes.len(), true, 0)?;
        let mut slice = Budget::WorkUnits(u64::from(1 + self.config.max_linear_iterations));

        solver.advance(
            system,
            preconditioner,
            workspace.coordinate_rhs,
            workspace.coordinate,
            &mut linear,
            &mut slice,
        )?;
        charge(budget, report, solver.spent())?;
        report.linear_iterations = report
            .linear_iterations
            .saturating_add(solver.stats().iterations);

        for (position, &x) in nodes.positions.iter_mut().zip(workspace.coordinate.iter()) {
            position[axis] = x;
        }

        Ok(())
    }

    /// Velocities from the motion of the step, damping and ground contact.
    fn finish(&self, nodes: &mut Nodes<'_, S>, workspace: &Buffers<'_, S>, dt: S) {
        let keep = (S::ONE - self.config.damping * dt) / dt;

        for ((v, &x), &start) in nodes
            .velocities
            .iter_mut()
            .zip(nodes.positions.iter())
            .zip(workspace.start.iter())
        {
            *v = scale(sub(x, start), keep);
        }

        if let Some(height) = self.config.ground {
            for (x, v) in nodes.positions.iter_mut().zip(nodes.velocities.iter_mut()) {
                ground_contact(x, v, height, self.config.friction);
            }
        }
    }
}

/// Charges `work` to the budget and records it in the report.
fn charge(budget: &mut Budget, report: &mut StepReport, work: Work) -> Result<(), Error> {
    budget.charge(work)?;
    report.spent = report.spent.saturating_add(work);

    Ok(())
}

/// Lifts a node below the ground onto it, removes its downward velocity and slows its
/// sliding by Coulomb friction with the removed velocity as the normal impulse.
fn ground_contact<S: Scalar>(x: &mut Vec3<S>, v: &mut Vec3<S>, height: S, friction: S) {
    if x[1] >= height {
        return;
    }

    x[1] = height;

    if v[1] >= S::ZERO {
        return;
    }

    let impulse = -v[1];
    v[1] = S::ZERO;

    let slide = (v[0] * v[0] + v[2] * v[2]).sqrt();

    if slide <= S::ZERO {
        return;
    }

    let keep = (S::ONE - friction * impulse / slide).max(S::ZERO);
    v[0] *= keep;
    v[2] *= keep;
}
