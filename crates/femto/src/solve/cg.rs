//! The preconditioned conjugate gradient method, resumable and budgeted.

use crate::operator::LinearOperator;
use crate::{Error, Scalar, ensure_len};
use tempering_core::{Budget, Progress, StopReason, Work};

use crate::solve::Workspace;
use crate::solve::preconditioner::Preconditioner;
use crate::solve::vector::{axpy, dot, norm, xpby};

/// What the initial residual costs: one operator application, no iteration.
const START_COST: Work = Work::new(0, 1, 1);

/// What one iteration costs: one step and one operator application.
const ITERATION_COST: Work = Work::new(1, 1, 1);

/// When a solve counts as converged, and when it gives up.
///
/// The solve converges once the Euclidean norm of the residual `b - A x` is at most
/// `max(relative * |b|, absolute)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Criteria<S> {
    /// Tolerance relative to the norm of the right-hand side. Not negative.
    pub relative: S,
    /// Absolute tolerance on the residual norm. Not negative.
    pub absolute: S,
    /// Number of iterations after which the solve stops with
    /// [`StopReason::Completed`], converged or not.
    pub max_iterations: u32,
}

impl<S: Scalar> Criteria<S> {
    /// Criteria with a relative tolerance only and no iteration limit.
    #[must_use]
    pub const fn relative(tolerance: S) -> Self {
        Self {
            relative: tolerance,
            absolute: S::ZERO,
            max_iterations: u32::MAX,
        }
    }

    /// Returns the criteria with the given absolute tolerance.
    #[must_use]
    pub const fn with_absolute(mut self, tolerance: S) -> Self {
        self.absolute = tolerance;
        self
    }

    /// Returns the criteria with the given iteration limit.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: u32) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Returns the residual norm at or below which a solve with right-hand side norm
    /// `rhs_norm` has converged.
    pub(crate) fn threshold(&self, rhs_norm: S) -> S {
        (self.relative * rhs_norm).max(self.absolute)
    }

    /// Returns `true` if both tolerances are finite and not negative.
    pub(crate) fn is_valid(&self) -> bool {
        self.relative.is_finite()
            && self.absolute.is_finite()
            && self.relative >= S::ZERO
            && self.absolute >= S::ZERO
    }
}

/// Residual statistics of a solve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResidualStats<S> {
    /// Iterations performed since the solve started.
    pub iterations: u32,
    /// Euclidean norm of the right-hand side.
    pub rhs_norm: S,
    /// Residual norm of the initial guess.
    pub initial_residual: S,
    /// Residual norm of the current iterate, from the recurrence of the method.
    pub residual: S,
}

impl<S: Scalar> ResidualStats<S> {
    /// Statistics of a solve that has not started.
    pub(crate) const fn new() -> Self {
        Self {
            iterations: 0,
            rhs_norm: S::ZERO,
            initial_residual: S::ZERO,
            residual: S::ZERO,
        }
    }

    /// The residual norm divided by the norm of the right-hand side, or the residual norm
    /// itself if the right-hand side is zero.
    #[must_use]
    pub fn relative_residual(&self) -> S {
        if self.rhs_norm > S::ZERO {
            self.residual / self.rhs_norm
        } else {
            self.residual
        }
    }
}

/// Where a solve stands between two calls of [`ConjugateGradient::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Phase {
    /// Nothing has been computed; the next call forms the initial residual.
    Fresh,
    /// The work vectors hold a valid iteration state.
    Iterating,
    /// The solve ended for the given reason and further calls do nothing.
    Finished(StopReason),
}

/// A conjugate gradient solve for symmetric positive definite operators.
///
/// The solver owns only a handful of scalars. The vectors live in a [`Workspace`], the
/// operator and preconditioner are passed to every call, and the solution is updated in
/// place in the caller's `x`, which also provides the initial guess.
///
/// ```mermaid
/// stateDiagram-v2
///     [*] --> Fresh
///     Fresh --> Iterating: initial residual (1 work unit)
///     Fresh --> Finished: guess already converged
///     Iterating --> Iterating: iteration (1 step, 1 work unit)
///     Iterating --> Finished: converged or iteration limit
///     Finished --> Fresh: reset
/// ```
///
/// # Resuming
///
/// [`advance`](Self::advance) stops with [`StopReason::BudgetExhausted`] before the first
/// unit of work that does not fit the budget. Calling it again with the same operator,
/// preconditioner, right-hand side, `x` and workspace continues the same iteration: the
/// iterates are bit-identical to those of an uninterrupted solve.
///
/// With [`Identity`](crate::solve::preconditioner::Identity) this is the plain conjugate gradient
/// method; with [`Jacobi`](crate::solve::preconditioner::Jacobi) it is Jacobi-PCG.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::ConjugateGradientParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct ConjugateGradient<S> {
    /// When to stop.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// Inner product of the residual and the preconditioned residual of the current
    /// iterate.
    rho: S,
    /// Statistics gathered so far.
    stats: ResidualStats<S>,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> ConjugateGradient<S> {
    /// Creates a solver with the given stopping criteria.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if a
    /// tolerance is negative or not finite.
    pub fn new(criteria: Criteria<S>) -> Result<Self, Error> {
        if !criteria.is_valid() {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self {
            criteria,
            phase: Phase::Fresh,
            rho: S::ZERO,
            stats: ResidualStats::new(),
            spent: Work::ZERO,
        })
    }

    /// The stopping criteria.
    #[must_use]
    pub const fn criteria(&self) -> &Criteria<S> {
        &self.criteria
    }

    /// Residual statistics of the solve so far.
    #[must_use]
    pub const fn stats(&self) -> &ResidualStats<S> {
        &self.stats
    }

    /// The work charged to budgets since the solve began or was last
    /// [`reset`](Self::reset), summed over all calls of [`advance`](Self::advance).
    ///
    /// Unlike the [`Progress`] of a call this is also available after a call that failed,
    /// so a caller can account for the work done up to the error.
    #[must_use]
    pub const fn spent(&self) -> Work {
        self.spent
    }

    /// Returns `true` if the solve ended with a residual below the tolerance.
    #[must_use]
    pub fn is_converged(&self) -> bool {
        self.phase == Phase::Finished(StopReason::Converged)
    }

    /// Forgets the current solve so that the next [`advance`](Self::advance) starts a new
    /// one from whatever `x` it is given.
    pub const fn reset(&mut self) {
        self.phase = Phase::Fresh;
        self.rho = S::ZERO;
        self.stats = ResidualStats::new();
        self.spent = Work::ZERO;
    }

    /// Runs the solve for as long as `budget` allows.
    ///
    /// `x` holds the initial guess on the first call and the current iterate afterwards.
    /// The returned [`Progress`] reports the work of this call only and why it stopped:
    ///
    /// - [`StopReason::Converged`]: the residual met the tolerance.
    /// - [`StopReason::Completed`]: the iteration limit was reached first.
    /// - [`StopReason::BudgetExhausted`]: call again to continue.
    ///
    /// Once finished, further calls return the same reason without doing any work.
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `rhs`, `x` or the workspace does not match the
    ///   operator.
    /// - An [`Error::Core`] workspace error if the workspace lacks the preconditioner's
    ///   vector or the operator's scratch.
    /// - [`Error::NotPositiveDefinite`] if the operator or preconditioner turns out not to
    ///   be positive definite along a search direction, or a non-finite number appears.
    /// - Any error of the operator or the preconditioner.
    ///
    /// After an error the iterate `x` is the last one computed, and the solve should be
    /// [`reset`](Self::reset) before it is used again.
    pub fn advance<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &mut [S],
        workspace: &mut Workspace<'_, S>,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        check_shapes::<S, A, M>(operator, rhs, x, workspace)?;

        let mut spent = Work::ZERO;

        if self.phase == Phase::Fresh {
            if budget.charge(START_COST).is_err() {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }

            spent = spent.saturating_add(START_COST);
            self.spent = self.spent.saturating_add(START_COST);
            self.start(operator, preconditioner, rhs, x, workspace)?;
        }

        loop {
            if let Phase::Finished(reason) = self.phase {
                return Ok(Progress::new(spent, reason));
            }

            if budget.charge(ITERATION_COST).is_err() {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }

            spent = spent.saturating_add(ITERATION_COST);
            self.spent = self.spent.saturating_add(ITERATION_COST);
            self.iterate(operator, preconditioner, x, workspace)?;
        }
    }

    /// Runs the solve to its end without a budget.
    ///
    /// Equivalent to [`advance`](Self::advance) with an unlimited budget, repeated until the
    /// solve finishes. Use [`Criteria::max_iterations`] to bound the work.
    ///
    /// # Errors
    ///
    /// The same as [`advance`](Self::advance).
    pub fn solve<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &mut [S],
        workspace: &mut Workspace<'_, S>,
    ) -> Result<StopReason, Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        loop {
            let mut budget = Budget::WorkUnits(u64::MAX);
            let progress =
                self.advance(operator, preconditioner, rhs, x, workspace, &mut budget)?;

            if progress.is_finished() {
                return Ok(progress.stop);
            }
        }
    }

    /// Forms the initial residual, checks it for convergence and sets up the first search
    /// direction.
    fn start<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &[S],
        workspace: &mut Workspace<'_, S>,
    ) -> Result<(), Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        operator.apply(x, workspace.product, workspace.scratch)?;

        for ((residual, &load), &product) in workspace
            .residual
            .iter_mut()
            .zip(rhs)
            .zip(&*workspace.product)
        {
            *residual = load - product;
        }

        let residual = norm(workspace.residual);
        self.stats = ResidualStats {
            iterations: 0,
            rhs_norm: norm(rhs),
            initial_residual: residual,
            residual,
        };
        self.phase = Phase::Iterating;

        if self.finish_if_done()? {
            return Ok(());
        }

        self.rho = precondition(preconditioner, workspace)?;
        let (direction, scaled_residual) = direction_and_preconditioned(workspace, M::IS_IDENTITY);
        direction.copy_from_slice(scaled_residual);

        Ok(())
    }

    /// Performs one conjugate gradient iteration: a step along the search direction, then
    /// the next direction.
    fn iterate<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        x: &mut [S],
        workspace: &mut Workspace<'_, S>,
    ) -> Result<(), Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        operator.apply(workspace.direction, workspace.product, workspace.scratch)?;

        let curvature = dot(workspace.direction, workspace.product);
        let step = self.rho / curvature;

        if !(curvature > S::ZERO && step.is_finite()) {
            return Err(Error::NotPositiveDefinite);
        }

        axpy(step, workspace.direction, x);
        axpy(-step, workspace.product, workspace.residual);
        self.stats.iterations += 1;
        self.stats.residual = norm(workspace.residual);

        if self.finish_if_done()? {
            return Ok(());
        }

        let rho = precondition(preconditioner, workspace)?;
        let correction = rho / self.rho;
        self.rho = rho;

        let (direction, scaled_residual) = direction_and_preconditioned(workspace, M::IS_IDENTITY);
        xpby(scaled_residual, correction, direction);

        Ok(())
    }

    /// Ends the solve if the residual meets the tolerance or the iteration limit is
    /// reached. Returns `true` if it did.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if the residual norm is not finite.
    fn finish_if_done(&mut self) -> Result<bool, Error> {
        let threshold = (self.criteria.relative * self.stats.rhs_norm).max(self.criteria.absolute);

        if !self.stats.residual.is_finite() {
            return Err(Error::NotPositiveDefinite);
        }

        if self.stats.residual <= threshold {
            self.phase = Phase::Finished(StopReason::Converged);
        } else if self.stats.iterations >= self.criteria.max_iterations {
            self.phase = Phase::Finished(StopReason::Completed);
        }

        Ok(matches!(self.phase, Phase::Finished(_)))
    }
}

/// Checks that the right-hand side, the iterate and the workspace fit the operator and the
/// preconditioner.
fn check_shapes<S, A, M>(
    operator: &A,
    rhs: &[S],
    x: &[S],
    workspace: &Workspace<'_, S>,
) -> Result<(), Error>
where
    A: LinearOperator<S>,
    M: Preconditioner<S>,
{
    let dim = operator.dim();
    let preconditioned = if M::IS_IDENTITY { 0 } else { dim };

    ensure_len(dim, rhs.len())?;
    ensure_len(dim, x.len())?;
    ensure_len(dim, workspace.dim())?;
    tempering_core::ensure_capacity(preconditioned, workspace.preconditioned.len())?;
    tempering_core::ensure_capacity(operator.scratch_len(), workspace.scratch.len())?;

    Ok(())
}

/// Applies the preconditioner to the residual and returns the inner product of the residual
/// with the result.
///
/// # Errors
///
/// Returns [`Error::NotPositiveDefinite`] if that inner product is not positive and finite,
/// which a symmetric positive definite preconditioner cannot produce for a non-zero
/// residual.
fn precondition<S, M>(preconditioner: &M, workspace: &mut Workspace<'_, S>) -> Result<S, Error>
where
    S: Scalar,
    M: Preconditioner<S>,
{
    if !M::IS_IDENTITY {
        preconditioner.apply(workspace.residual, workspace.preconditioned)?;
    }

    let rho = dot(
        workspace.residual,
        preconditioned(workspace, M::IS_IDENTITY),
    );

    if rho > S::ZERO && rho.is_finite() {
        Ok(rho)
    } else {
        Err(Error::NotPositiveDefinite)
    }
}

/// Returns the preconditioned residual: the residual itself for the identity.
fn preconditioned<'w, S>(workspace: &'w Workspace<'_, S>, identity: bool) -> &'w [S] {
    if identity {
        workspace.residual
    } else {
        workspace.preconditioned
    }
}

/// Returns the search direction mutably together with the preconditioned residual.
fn direction_and_preconditioned<'w, S>(
    workspace: &'w mut Workspace<'_, S>,
    identity: bool,
) -> (&'w mut [S], &'w [S]) {
    if identity {
        (workspace.direction, workspace.residual)
    } else {
        (workspace.direction, workspace.preconditioned)
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
