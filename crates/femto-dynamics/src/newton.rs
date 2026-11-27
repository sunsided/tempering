//! Newton's method with conjugate gradients and a backtracking line search.

use femto_core::boundary::DofMask;
use femto_core::operator::{Constrained, split_scratch};
use femto_core::{Error, Scalar, ensure_len};
use femto_solve::preconditioner::{Identity, Preconditioner};
use femto_solve::{ConjugateGradient, Criteria, LinearOperator, Workspace};
use temper_core::{Budget, Progress, StopReason, Work};

use crate::Objective;
use crate::objective::Linearized;

/// What one sweep over the elements costs: a gradient or a value of the objective.
const SWEEP: Work = Work::new(0, 1, 1);

/// How the inner conjugate gradient solve of a [`Newton`] step is preconditioned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Preconditioning {
    /// Plain conjugate gradients.
    None,
    /// Division by the main diagonal of the Hessian at the initial guess of the solve.
    ///
    /// The diagonal is evaluated once per solve with [`Objective::hessian_diagonal`], as
    /// one sweep, and reused for every step. Entries that are not
    /// positive are replaced by their magnitude, or by one if they vanish, so the
    /// preconditioner stays positive definite where the Hessian is not.
    #[default]
    Jacobi,
}

/// Parameters of a [`Newton`] solve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NewtonConfig<S> {
    /// The solve converges when the Euclidean norm of the gradient on the free degrees of
    /// freedom is at most `max(absolute, relative * initial norm)`.
    pub absolute: S,
    /// See [`absolute`](Self::absolute).
    pub relative: S,
    /// Number of accepted steps after which the solve stops with
    /// [`StopReason::Completed`].
    pub max_iterations: u32,
    /// Relative residual at which the inner conjugate gradient solve of each step stops.
    /// Loose values (`1e-2`) give cheap inexact Newton steps, tight ones quadratic
    /// convergence.
    pub linear_tolerance: S,
    /// Iteration limit of each inner conjugate gradient solve.
    pub max_linear_iterations: u32,
    /// The Armijo constant: a step of length `t` along a direction with slope `s` is
    /// accepted if it lowers the objective by at least `sufficient_decrease * t * |s|`.
    pub sufficient_decrease: S,
    /// Number of times a step is halved before the solve fails with
    /// [`Error::LineSearchFailed`].
    pub max_backtracks: u32,
    /// Relative accuracy to which values of the objective are trusted.
    ///
    /// Close to the solution the decrease of the objective drops below its rounding error
    /// and values can no longer rank trial points. A trial whose value is within
    /// `value_resolution * |value|` of the current one is therefore judged by its gradient
    /// instead: it is accepted if the slope along the step has shrunk to at most 90 % of
    /// its initial magnitude. Zero disables this and makes the search purely value based.
    pub value_resolution: S,
    /// The preconditioner of the inner conjugate gradient solves.
    pub preconditioning: Preconditioning,
}

impl<S: Scalar> NewtonConfig<S> {
    /// A configuration with the given absolute tolerance and conservative defaults: no
    /// relative tolerance, 50 steps, inner tolerance `1e-6`, 1000 inner iterations, Armijo
    /// constant `1e-4`, 30 halvings, a value resolution of the square root of the machine
    /// epsilon and Jacobi preconditioning.
    #[must_use]
    pub fn new(absolute: S) -> Self {
        Self {
            absolute,
            relative: S::ZERO,
            max_iterations: 50,
            linear_tolerance: S::from_f64(1e-6),
            max_linear_iterations: 1000,
            sufficient_decrease: S::from_f64(1e-4),
            max_backtracks: 30,
            value_resolution: S::EPSILON.sqrt(),
            preconditioning: Preconditioning::Jacobi,
        }
    }

    /// Returns `true` if every tolerance is finite and in its valid range.
    fn is_valid(&self) -> bool {
        let tolerances = [
            self.absolute,
            self.relative,
            self.linear_tolerance,
            self.value_resolution,
        ];

        tolerances
            .iter()
            .all(|value| value.is_finite() && *value >= S::ZERO)
            && self.sufficient_decrease > S::ZERO
            && self.sufficient_decrease < S::ONE
    }
}

/// Statistics of a [`Newton`] solve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NewtonStats<S> {
    /// Accepted steps.
    pub iterations: u32,
    /// Conjugate gradient iterations summed over all steps, saturating.
    pub linear_iterations: u32,
    /// Gradient norm of the initial guess, on the free degrees of freedom.
    pub initial_residual: S,
    /// Gradient norm of the current iterate, on the free degrees of freedom.
    pub residual: S,
    /// Length of the last accepted step relative to the full Newton step. One means the
    /// line search did not have to shorten it.
    pub step_length: S,
}

/// Where a solve stands between two calls of [`Newton::advance`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Phase<S> {
    /// The gradient of the current iterate has to be evaluated.
    Gradient,
    /// The preconditioner of the inner linear solves has to be built.
    Precondition,
    /// The inner linear solve for the step is running.
    Linear,
    /// The line search along the computed step is running.
    Search(Search<S>),
    /// The solve ended for the given reason.
    Finished(StopReason),
}

/// The state of a line search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Search<S> {
    /// Objective value at the current iterate, once evaluated.
    start: Option<S>,
    /// Directional derivative of the objective along the step. Negative.
    slope: S,
    /// Fraction of the step to try next.
    length: S,
    /// Number of halvings so far.
    backtracks: u32,
    /// Value of the trial point at `length` if it has been evaluated, failed the decrease
    /// test and awaits the gradient test.
    pending: Option<S>,
}

/// What the line search decided about one trial point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// The trial point becomes the next iterate.
    Accepted,
    /// The step has to be shortened.
    Rejected,
    /// The next sweep does not fit the budget.
    OutOfBudget,
}

/// Fraction of the initial slope magnitude the slope at a trial point may have for the
/// gradient test of the line search to accept it.
const CURVATURE: f64 = 0.9;

/// Whether a phase finished its work or ran out of budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// The phase completed; continue with the next one.
    Continue,
    /// The next unit of work does not fit the budget.
    OutOfBudget,
}

/// The pieces of the caller's workspace.
struct Parts<'w, S> {
    /// The negative gradient with constrained entries zeroed: the right-hand side of the
    /// linear solve.
    rhs: &'w mut [S],
    /// The step.
    step: &'w mut [S],
    /// The trial point of the line search.
    trial: &'w mut [S],
    /// Reciprocals of the preconditioner's diagonal. Unused without preconditioning.
    inverse_diagonal: &'w mut [S],
    /// The buffer of the conjugate gradient workspace.
    linear: &'w mut [S],
    /// Scratch for evaluations of the objective.
    scratch: &'w mut [S],
}

/// A Newton-Krylov minimizer for an [`Objective`], resumable and budgeted.
///
/// Each iteration evaluates the gradient, solves the Newton system with matrix-free
/// conjugate gradients, and backtracks along the step until the objective decreases
/// sufficiently:
///
/// ```mermaid
/// stateDiagram-v2
///     [*] --> Gradient
///     Gradient --> Finished: converged or iteration limit
///     Gradient --> Precondition: first step, Jacobi
///     Precondition --> Linear: Hessian diagonal
///     Gradient --> Linear: 1 sweep
///     Linear --> Search: CG done, 1 sweep per iteration
///     Search --> Gradient: step accepted, 1 or 2 sweeps per trial
///     Finished --> Gradient: reset
/// ```
///
/// # Robustness
///
/// - If the Hessian is indefinite, conjugate gradients stop at the first direction of
///   non-positive curvature and the step found so far is used; if there is none, the step
///   is the steepest descent direction.
/// - A trial point where the objective cannot be evaluated
///   ([`Error::InvertedElement`]) counts as a rejected step and is halved.
/// - Where rounding hides the decrease of the objective, trial points are judged by their
///   gradient (see [`NewtonConfig::value_resolution`]), so tight tolerances stay reachable.
/// - Degrees of freedom flagged in the [`DofMask`] keep the values they have in `x`.
///
/// # Budget
///
/// One sweep over the elements, a gradient, a value or a Hessian application, is one work
/// unit. [`advance`](Self::advance) stops before the sweep that does not fit and resumes
/// in the same phase; the iterates do not depend on how the budget is sliced. The
/// workspace holds the state between calls and must be kept untouched.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::NewtonParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct Newton<S> {
    /// Parameters of the solve.
    config: NewtonConfig<S>,
    /// Progress across calls.
    phase: Phase<S>,
    /// The inner linear solver and its state.
    linear: ConjugateGradient<S>,
    /// Statistics gathered so far.
    stats: NewtonStats<S>,
}

impl<S: Scalar> Newton<S> {
    /// Creates a solver.
    ///
    /// # Errors
    ///
    /// Returns [`temper_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if a
    /// tolerance is negative or not finite, or the Armijo constant is not in `(0, 1)`.
    pub fn new(config: NewtonConfig<S>) -> Result<Self, Error> {
        if !config.is_valid() {
            return Err(Error::Core(temper_core::Error::InvalidParameter));
        }

        let criteria = Criteria::relative(config.linear_tolerance)
            .with_max_iterations(config.max_linear_iterations);

        Ok(Self {
            config,
            phase: Phase::Gradient,
            linear: ConjugateGradient::new(criteria)?,
            stats: Self::fresh_stats(),
        })
    }

    /// Statistics of a solve that has not started.
    fn fresh_stats() -> NewtonStats<S> {
        NewtonStats {
            iterations: 0,
            linear_iterations: 0,
            initial_residual: S::ZERO,
            residual: S::ZERO,
            step_length: S::ZERO,
        }
    }

    /// Returns the workspace length a solve of `problem` needs: nine vectors plus twice
    /// the problem's scratch. The length does not depend on the configuration.
    #[must_use]
    pub fn workspace_len<P: Objective<S>>(problem: &P) -> usize {
        9 * problem.dim() + 2 * problem.scratch_len()
    }

    /// Statistics of the solve so far.
    #[must_use]
    pub const fn stats(&self) -> &NewtonStats<S> {
        &self.stats
    }

    /// The parameters of the solve.
    #[must_use]
    pub const fn config(&self) -> &NewtonConfig<S> {
        &self.config
    }

    /// Forgets the current solve so that the next [`advance`](Self::advance) starts a new
    /// one from whatever `x` it is given.
    pub fn reset(&mut self) {
        self.phase = Phase::Gradient;
        self.linear.reset();
        self.stats = Self::fresh_stats();
    }

    /// Runs the minimization for as long as `budget` allows.
    ///
    /// `x` holds the initial guess on the first call and the current iterate afterwards.
    /// The entries flagged in `constrained` are never changed. The returned [`Progress`]
    /// reports the work of this call and why it stopped: [`StopReason::Converged`],
    /// [`StopReason::Completed`] (iteration limit) or [`StopReason::BudgetExhausted`].
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `x` or the mask does not match the problem.
    /// - An [`Error::Core`] workspace error if `workspace` is shorter than
    ///   [`workspace_len`](Self::workspace_len).
    /// - [`Error::LineSearchFailed`] if no step length reduces the objective.
    /// - [`temper_core::Error::NonFiniteEnergy`], wrapped, if the gradient is not finite.
    /// - Any error of the objective at the current iterate.
    pub fn advance<P: Objective<S>>(
        &mut self,
        problem: &P,
        constrained: DofMask<'_>,
        x: &mut [S],
        workspace: &mut [S],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        ensure_len(problem.dim(), x.len())?;
        ensure_len(problem.dim(), constrained.len())?;

        let mut parts = split(workspace, problem.dim(), problem.scratch_len())?;
        let mut spent = Work::ZERO;

        loop {
            let flow = match self.phase {
                Phase::Finished(reason) => return Ok(Progress::new(spent, reason)),
                Phase::Gradient => {
                    self.evaluate_gradient(problem, constrained, x, &mut parts, budget, &mut spent)?
                }
                Phase::Precondition => self.build_preconditioner(
                    problem,
                    constrained,
                    x,
                    &mut parts,
                    budget,
                    &mut spent,
                )?,
                Phase::Linear => {
                    self.solve_step(problem, constrained, x, &mut parts, budget, &mut spent)?
                }
                Phase::Search(search) => {
                    self.search(problem, search, x, &mut parts, budget, &mut spent)?
                }
            };

            if flow == Flow::OutOfBudget {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }
        }
    }

    /// Evaluates the gradient, decides whether the solve is done, and otherwise prepares
    /// the linear solve.
    fn evaluate_gradient<P: Objective<S>>(
        &mut self,
        problem: &P,
        constrained: DofMask<'_>,
        x: &[S],
        parts: &mut Parts<'_, S>,
        budget: &mut Budget,
        spent: &mut Work,
    ) -> Result<Flow, Error> {
        if !charge(budget, spent, SWEEP) {
            return Ok(Flow::OutOfBudget);
        }

        problem.residual(x, parts.rhs, parts.scratch)?;
        constrained.zero_constrained(parts.rhs)?;

        let mut squared = S::ZERO;

        for entry in parts.rhs.iter_mut() {
            squared += *entry * *entry;
            *entry = -*entry;
        }

        let norm = squared.sqrt();

        if !norm.is_finite() {
            return Err(Error::Core(temper_core::Error::NonFiniteEnergy));
        }

        if self.stats.iterations == 0 {
            self.stats.initial_residual = norm;
        }

        self.stats.residual = norm;
        self.phase = self.phase_after_gradient(norm);

        if self.phase == Phase::Linear {
            self.linear.reset();
            parts.step.fill(S::ZERO);

            if self.stats.iterations == 0 && self.config.preconditioning == Preconditioning::Jacobi
            {
                self.phase = Phase::Precondition;
            }
        }

        Ok(Flow::Continue)
    }

    /// Evaluates the diagonal of the Hessian and stores the reciprocals of its entries,
    /// made positive, for the inner solves of this Newton solve.
    fn build_preconditioner<P: Objective<S>>(
        &mut self,
        problem: &P,
        constrained: DofMask<'_>,
        x: &[S],
        parts: &mut Parts<'_, S>,
        budget: &mut Budget,
        spent: &mut Work,
    ) -> Result<Flow, Error> {
        if !charge(budget, spent, SWEEP) {
            return Ok(Flow::OutOfBudget);
        }

        problem.hessian_diagonal(x, parts.inverse_diagonal, parts.scratch)?;

        for (index, entry) in parts.inverse_diagonal.iter_mut().enumerate() {
            let inverse = S::ONE / entry.abs();
            let usable = inverse.is_finite() && inverse > S::ZERO;

            *entry = if usable && !constrained.is_constrained(index) {
                inverse
            } else {
                S::ONE
            };
        }

        self.phase = Phase::Linear;

        Ok(Flow::Continue)
    }

    /// Returns the phase that follows a gradient of the given norm.
    fn phase_after_gradient(&self, norm: S) -> Phase<S> {
        let threshold =
            (self.config.relative * self.stats.initial_residual).max(self.config.absolute);

        if norm <= threshold {
            Phase::Finished(StopReason::Converged)
        } else if self.stats.iterations >= self.config.max_iterations {
            Phase::Finished(StopReason::Completed)
        } else {
            Phase::Linear
        }
    }

    /// Advances the inner conjugate gradient solve and, once it ends, turns its result into
    /// a descent direction.
    fn solve_step<P: Objective<S>>(
        &mut self,
        problem: &P,
        constrained: DofMask<'_>,
        x: &[S],
        parts: &mut Parts<'_, S>,
        budget: &mut Budget,
        spent: &mut Work,
    ) -> Result<Flow, Error> {
        let operator = Constrained::new(Linearized { problem, point: x }, constrained)?;
        let jacobi = self.config.preconditioning == Preconditioning::Jacobi;
        let mut workspace =
            Workspace::new(parts.linear, operator.dim(), jacobi, operator.scratch_len())?;
        let before = (self.linear.stats().iterations, self.linear.spent());
        let outcome = if jacobi {
            let scaling = InverseDiagonal(parts.inverse_diagonal);
            self.linear.advance(
                &operator,
                &scaling,
                parts.rhs,
                parts.step,
                &mut workspace,
                budget,
            )
        } else {
            self.linear.advance(
                &operator,
                &Identity,
                parts.rhs,
                parts.step,
                &mut workspace,
                budget,
            )
        };
        let after = self.linear.spent();
        self.stats.linear_iterations = self
            .stats
            .linear_iterations
            .saturating_add(self.linear.stats().iterations - before.0);
        *spent = spent.saturating_add(Work::new(
            after.steps - before.1.steps,
            after.evaluations - before.1.evaluations,
            after.work_units - before.1.work_units,
        ));

        match outcome {
            Ok(progress) if progress.stop == StopReason::BudgetExhausted => {
                return Ok(Flow::OutOfBudget);
            }
            Ok(_) => {}
            Err(Error::NotPositiveDefinite) => {
                if self.linear.stats().iterations == 0 {
                    parts.step.copy_from_slice(parts.rhs);
                }
            }
            Err(error) => return Err(error),
        }

        self.phase = Phase::Search(Search {
            start: None,
            slope: descent_slope(parts),
            length: S::ONE,
            backtracks: 0,
            pending: None,
        });

        Ok(Flow::Continue)
    }

    /// Backtracks along the step until a trial point is acceptable, then makes it the
    /// iterate.
    fn search<P: Objective<S>>(
        &mut self,
        problem: &P,
        mut search: Search<S>,
        x: &mut [S],
        parts: &mut Parts<'_, S>,
        budget: &mut Budget,
        spent: &mut Work,
    ) -> Result<Flow, Error> {
        let start = match search.start {
            Some(start) => start,
            None if charge(budget, spent, SWEEP) => problem.value(x, parts.scratch)?,
            None => return Ok(Flow::OutOfBudget),
        };
        search.start = Some(start);

        loop {
            self.phase = Phase::Search(search);

            if search.backtracks > self.config.max_backtracks {
                return Err(Error::LineSearchFailed);
            }

            let verdict = self.judge(problem, start, &mut search, x, parts, budget, spent)?;
            self.phase = Phase::Search(search);

            match verdict {
                Verdict::Accepted => break,
                Verdict::OutOfBudget => return Ok(Flow::OutOfBudget),
                Verdict::Rejected => {
                    search.length *= S::from_f64(0.5);
                    search.backtracks += 1;
                    search.pending = None;
                }
            }
        }

        x.copy_from_slice(parts.trial);
        self.stats.iterations += 1;
        self.stats.step_length = search.length;
        self.phase = Phase::Gradient;

        Ok(Flow::Continue)
    }

    /// Judges the trial point at the current step length: first by the decrease of the
    /// objective and, where rounding makes values indistinguishable, by its gradient.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pieces of one solve, borrowed separately so that they can be split"
    )]
    fn judge<P: Objective<S>>(
        &self,
        problem: &P,
        start: S,
        search: &mut Search<S>,
        x: &[S],
        parts: &mut Parts<'_, S>,
        budget: &mut Budget,
        spent: &mut Work,
    ) -> Result<Verdict, Error> {
        let value = match search.pending {
            Some(value) => value,
            None if charge(budget, spent, SWEEP) => {
                for ((trial, &current), &step) in parts.trial.iter_mut().zip(x).zip(&*parts.step) {
                    *trial = current + search.length * step;
                }

                let Some(value) = trial_value(problem, parts)? else {
                    return Ok(Verdict::Rejected);
                };

                value
            }
            None => return Ok(Verdict::OutOfBudget),
        };
        let slack = S::from_f64(16.0) * S::EPSILON * start.abs();
        let decrease = self.config.sufficient_decrease * search.length * search.slope;

        if value <= start + decrease + slack {
            return Ok(Verdict::Accepted);
        }

        if value > start + self.config.value_resolution * start.abs().max(value.abs()) {
            return Ok(Verdict::Rejected);
        }

        search.pending = Some(value);

        if !charge(budget, spent, SWEEP) {
            return Ok(Verdict::OutOfBudget);
        }

        problem.residual(parts.trial, parts.rhs, parts.scratch)?;
        let slope = dot(parts.rhs, parts.step);

        if slope.abs() <= S::from_f64(CURVATURE) * search.slope.abs() {
            Ok(Verdict::Accepted)
        } else {
            Ok(Verdict::Rejected)
        }
    }
}

/// Multiplication by stored reciprocals of a diagonal: the Jacobi preconditioner.
struct InverseDiagonal<'a, S>(&'a [S]);

impl<S: Scalar> Preconditioner<S> for InverseDiagonal<'_, S> {
    fn apply(&self, residual: &[S], out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.0.len(), residual.len())?;
        ensure_len(self.0.len(), out.len())?;

        for ((entry, &value), &inverse) in out.iter_mut().zip(residual).zip(self.0) {
            *entry = value * inverse;
        }

        Ok(())
    }
}

/// Evaluates the objective at the trial point. Returns `None` where it cannot be evaluated
/// or is not finite, which the line search treats as a rejected step.
fn trial_value<S: Scalar, P: Objective<S>>(
    problem: &P,
    parts: &mut Parts<'_, S>,
) -> Result<Option<S>, Error> {
    match problem.value(parts.trial, parts.scratch) {
        Ok(value) => Ok(Some(value).filter(|value| value.is_finite())),
        Err(Error::InvertedElement) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Deducts `cost` from the budget and adds it to `spent`. Returns `false`, changing
/// nothing, if it does not fit.
fn charge(budget: &mut Budget, spent: &mut Work, cost: Work) -> bool {
    if budget.charge(cost).is_err() {
        return false;
    }

    *spent = spent.saturating_add(cost);

    true
}

/// Returns `a . b`.
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter()
        .zip(b)
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// Returns the slope of the objective along the step, replacing the step by the steepest
/// descent direction if it does not point downhill.
fn descent_slope<S: Scalar>(parts: &mut Parts<'_, S>) -> S {
    let slope = -dot(parts.rhs, parts.step);

    if slope < S::ZERO && slope.is_finite() {
        return slope;
    }

    parts.step.copy_from_slice(parts.rhs);

    -dot(parts.rhs, parts.rhs)
}

/// Splits the caller's workspace into the pieces of a solve with `dim` unknowns.
fn split<S>(
    workspace: &mut [S],
    dim: usize,
    problem_scratch: usize,
) -> Result<Parts<'_, S>, Error> {
    let (rhs, rest) = split_scratch(workspace, dim)?;
    let (step, rest) = split_scratch(rest, dim)?;
    let (trial, rest) = split_scratch(rest, dim)?;
    let (inverse_diagonal, rest) = split_scratch(rest, dim)?;
    let (linear, rest) = split_scratch(rest, 5 * dim + problem_scratch)?;
    let (scratch, _) = split_scratch(rest, problem_scratch)?;

    Ok(Parts {
        rhs,
        step,
        trial,
        inverse_diagonal,
        linear,
        scratch,
    })
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
