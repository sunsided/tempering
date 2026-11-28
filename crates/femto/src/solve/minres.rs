//! The minimal residual method for symmetric operators, resumable and budgeted.

use crate::operator::LinearOperator;
use crate::{Error, Scalar, ensure_len};
use tempering_core::{Budget, Progress, Scratch, StopReason, Work};

use crate::solve::preconditioner::Preconditioner;
use crate::solve::vector::{axpy, dot};
use crate::solve::{Criteria, ResidualStats};

/// What the start costs: one operator application, no iteration.
const START_COST: Work = Work::new(0, 1, 1);

/// What one iteration costs: one step and one operator application.
const ITERATION_COST: Work = Work::new(1, 1, 1);

/// Work memory for one [`Minres`] solve: six vectors and the operator's scratch, carved
/// from one caller buffer.
///
/// Between two calls of [`Minres::advance`] the workspace holds the state of the
/// iteration. Keep it, untouched, for as long as the solve is to be resumed.
#[derive(Debug)]
pub struct MinresWorkspace<'a, S> {
    /// The previous Lanczos vector, unpreconditioned.
    previous: &'a mut [S],
    /// The current Lanczos vector, unpreconditioned.
    current: &'a mut [S],
    /// The preconditioned current Lanczos vector, and the operator product.
    work: &'a mut [S],
    /// The normalized preconditioned Lanczos vector of the iteration.
    lanczos: &'a mut [S],
    /// One of the two most recent search directions.
    first_direction: &'a mut [S],
    /// The other of the two most recent search directions.
    second_direction: &'a mut [S],
    /// Scratch handed to the operator.
    scratch: &'a mut [S],
}

impl<'a, S: Scalar> MinresWorkspace<'a, S> {
    /// Returns the buffer length a solve with `dim` unknowns needs: six vectors plus
    /// `operator_scratch` entries.
    #[must_use]
    pub const fn required_len(dim: usize, operator_scratch: usize) -> usize {
        6 * dim + operator_scratch
    }

    /// Splits `buffer` for a solve of `operator`.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if the
    /// buffer is shorter than [`required_len`](Self::required_len).
    pub fn for_operator<A: LinearOperator<S>>(
        buffer: &'a mut [S],
        operator: &A,
    ) -> Result<Self, Error> {
        let (dim, extra) = (operator.dim(), operator.scratch_len());
        tempering_core::ensure_capacity(Self::required_len(dim, extra), buffer.len())?;

        let rest = Scratch::new(buffer);
        let (previous, rest) = rest.take(dim)?;
        let (current, rest) = rest.take(dim)?;
        let (work, rest) = rest.take(dim)?;
        let (lanczos, rest) = rest.take(dim)?;
        let (first_direction, rest) = rest.take(dim)?;
        let (second_direction, rest) = rest.take(dim)?;
        let (scratch, _) = rest.take(extra)?;

        Ok(Self {
            previous,
            current,
            work,
            lanczos,
            first_direction,
            second_direction,
            scratch,
        })
    }

    /// Number of unknowns the workspace was sized for.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.current.len()
    }
}

/// Where a solve stands between two calls of [`Minres::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Phase {
    /// Nothing has been computed.
    Fresh,
    /// The workspace holds a valid iteration state.
    Iterating,
    /// The solve ended for the given reason.
    Finished(StopReason),
}

/// The scalar recurrences of the Lanczos process and the Givens rotations that turn it
/// into a least-squares solve (Paige and Saunders, 1975).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Recurrence<S> {
    /// The current Lanczos coefficient `beta_k`.
    beta: S,
    /// The previous one, `beta_{k-1}`.
    previous_beta: S,
    /// The sub-diagonal entry carried into the next rotation.
    pending: S,
    /// The super-super-diagonal entry produced by the last rotation.
    epsilon: S,
    /// The cosine of the last rotation. Starts at `-1`, which makes the first rotation
    /// act on `alpha` with the sign the recurrence expects.
    cosine: S,
    /// The sine of the last rotation.
    sine: S,
    /// The last entry of the rotated right-hand side: the residual norm estimate, signed.
    phi: S,
    /// `true` once the first direction slot holds the newest direction.
    flipped: bool,
}

/// A MINRES solve: minimizes the residual over a Krylov space for symmetric operators that
/// may be indefinite.
///
/// Where [`ConjugateGradient`](crate::solve::ConjugateGradient) needs a positive definite
/// operator, MINRES needs only symmetry. That covers saddle-point systems (constraints by
/// Lagrange multipliers, mixed formulations), shifted operators `K - omega^2 M` of
/// frequency-domain problems, and stiffness matrices of buckled or inverted states inside
/// Newton's method. The residual norm decreases monotonically. The preconditioner, if any,
/// must be symmetric positive definite; the residual is then measured in the norm of its
/// inverse, which is the Euclidean norm for [`Identity`](crate::solve::preconditioner::Identity).
///
/// The interface and the budget accounting are those of the conjugate gradient solver: one
/// operator application per iteration, bit-identical resumption, the solution updated in
/// place.
///
/// # Examples
///
/// ```
/// use femto::solve::preconditioner::Identity;
/// use femto::solve::{Criteria, CsrView, Minres, MinresWorkspace};
///
/// // A symmetric indefinite matrix: eigenvalues 3 and -1.
/// let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[1.0_f64, 2.0, 2.0, 1.0])?;
/// let mut x = [0.0; 2];
/// let mut buffer = [0.0; 12];
/// let mut workspace = MinresWorkspace::for_operator(&mut buffer, &matrix)?;
/// let mut solver = Minres::new(Criteria::relative(1e-12))?;
///
/// solver.solve(&matrix, &Identity, &[3.0, 3.0], &mut x, &mut workspace)?;
///
/// assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::MinresParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct Minres<S> {
    /// When to stop.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// The scalar state of the iteration.
    recurrence: Recurrence<S>,
    /// Statistics gathered so far.
    stats: ResidualStats<S>,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> Minres<S> {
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
            recurrence: Recurrence::new(),
            stats: ResidualStats::new(),
            spent: Work::ZERO,
        })
    }

    /// Residual statistics of the solve so far. The residual is the estimate of the
    /// recurrence, in the norm described on [`Minres`].
    #[must_use]
    pub const fn stats(&self) -> &ResidualStats<S> {
        &self.stats
    }

    /// The work charged to budgets since the solve began or was last reset.
    #[must_use]
    pub const fn spent(&self) -> Work {
        self.spent
    }

    /// Returns `true` if the solve ended with a residual below the tolerance.
    #[must_use]
    pub fn is_converged(&self) -> bool {
        self.phase == Phase::Finished(StopReason::Converged)
    }

    /// Forgets the current solve; the next call starts over from the `x` it is given.
    pub fn reset(&mut self) {
        self.phase = Phase::Fresh;
        self.recurrence = Recurrence::new();
        self.stats = ResidualStats::new();
        self.spent = Work::ZERO;
    }

    /// Runs the solve for as long as `budget` allows.
    ///
    /// Stops with [`StopReason::Converged`], [`StopReason::Completed`] (iteration limit)
    /// or [`StopReason::BudgetExhausted`] (call again to continue), exactly like
    /// [`ConjugateGradient::advance`](crate::solve::ConjugateGradient::advance).
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `rhs`, `x` or the workspace does not match the
    ///   operator, and a workspace error if the operator's scratch does not fit.
    /// - [`Error::NotPositiveDefinite`] if the preconditioner is not positive definite or a
    ///   non-finite number appears.
    /// - Any error of the operator or the preconditioner.
    pub fn advance<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &mut [S],
        workspace: &mut MinresWorkspace<'_, S>,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        check_shapes(operator, rhs, x, workspace)?;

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
    /// # Errors
    ///
    /// The same as [`advance`](Self::advance).
    pub fn solve<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &mut [S],
        workspace: &mut MinresWorkspace<'_, S>,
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

    /// Forms the initial residual and the first Lanczos vector.
    fn start<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &[S],
        workspace: &mut MinresWorkspace<'_, S>,
    ) -> Result<(), Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        preconditioner.apply(rhs, workspace.work)?;
        let rhs_norm = positive_sqrt(dot(rhs, workspace.work))?;

        operator.apply(x, workspace.work, workspace.scratch)?;

        for ((residual, &load), &product) in
            workspace.current.iter_mut().zip(rhs).zip(&*workspace.work)
        {
            *residual = load - product;
        }

        workspace.previous.copy_from_slice(workspace.current);
        workspace.first_direction.fill(S::ZERO);
        workspace.second_direction.fill(S::ZERO);
        preconditioner.apply(workspace.current, workspace.work)?;

        let beta = positive_sqrt(dot(workspace.current, workspace.work))?;

        self.recurrence = Recurrence {
            beta,
            phi: beta,
            ..Recurrence::new()
        };
        self.stats = ResidualStats {
            iterations: 0,
            rhs_norm,
            initial_residual: beta,
            residual: beta,
        };
        self.phase = Phase::Iterating;
        self.finish_if_done()?;

        Ok(())
    }

    /// Performs one Lanczos step, one Givens rotation and the update of `x`.
    fn iterate<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        x: &mut [S],
        workspace: &mut MinresWorkspace<'_, S>,
    ) -> Result<(), Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        let alpha = self.lanczos_step(operator, workspace)?;

        preconditioner.apply(workspace.current, workspace.work)?;

        let next_beta = positive_sqrt(dot(workspace.current, workspace.work))?;
        let (gamma, delta, previous_epsilon, phi) = self.rotate(alpha, next_beta);

        update_direction(
            workspace,
            &mut self.recurrence,
            gamma,
            delta,
            previous_epsilon,
        );
        axpy(phi, newest_direction(workspace, self.recurrence.flipped), x);

        self.stats.iterations += 1;
        self.stats.residual = self.recurrence.phi.abs();
        self.finish_if_done()?;

        Ok(())
    }

    /// Normalizes the preconditioned Lanczos vector, applies the operator, and
    /// orthogonalizes against the two previous vectors. Returns the diagonal coefficient
    /// `alpha`; afterwards `previous` and `current` hold the shifted unpreconditioned
    /// vectors.
    fn lanczos_step<A: LinearOperator<S>>(
        &mut self,
        operator: &A,
        workspace: &mut MinresWorkspace<'_, S>,
    ) -> Result<S, Error> {
        let Recurrence {
            beta,
            previous_beta,
            ..
        } = self.recurrence;
        let inverse = S::ONE / beta;

        for (target, &source) in workspace.lanczos.iter_mut().zip(&*workspace.work) {
            *target = inverse * source;
        }

        operator.apply(workspace.lanczos, workspace.work, workspace.scratch)?;

        if self.stats.iterations > 0 {
            axpy(-beta / previous_beta, workspace.previous, workspace.work);
        }

        let alpha = dot(workspace.lanczos, workspace.work);

        axpy(-alpha / beta, workspace.current, workspace.work);
        workspace.previous.copy_from_slice(workspace.current);
        workspace.current.copy_from_slice(workspace.work);

        if !alpha.is_finite() {
            return Err(Error::NotPositiveDefinite);
        }

        Ok(alpha)
    }

    /// Applies the previous rotation to the new column of the tridiagonal matrix and forms
    /// the next one. Returns `gamma`, `delta`, the previous `epsilon` and the step `phi`.
    fn rotate(&mut self, alpha: S, next_beta: S) -> (S, S, S, S) {
        let state = &mut self.recurrence;
        let previous_epsilon = state.epsilon;
        let delta = state.cosine * state.pending + state.sine * alpha;
        let gamma_bar = state.sine * state.pending - state.cosine * alpha;

        state.epsilon = state.sine * next_beta;
        state.pending = -state.cosine * next_beta;

        let gamma = (gamma_bar * gamma_bar + next_beta * next_beta)
            .sqrt()
            .max(S::EPSILON);

        state.cosine = gamma_bar / gamma;
        state.sine = next_beta / gamma;

        let phi = state.cosine * state.phi;

        state.phi *= state.sine;
        state.previous_beta = state.beta;
        state.beta = next_beta;

        (gamma, delta, previous_epsilon, phi)
    }

    /// Ends the solve if the residual meets the tolerance, the iteration limit is reached,
    /// or the Krylov space is exhausted (`beta = 0`, the exact solution has been found).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if the residual estimate is not finite.
    fn finish_if_done(&mut self) -> Result<(), Error> {
        if !self.stats.residual.is_finite() {
            return Err(Error::NotPositiveDefinite);
        }

        let exhausted = self.recurrence.beta == S::ZERO;

        if self.stats.residual <= self.criteria.threshold(self.stats.rhs_norm) || exhausted {
            self.phase = Phase::Finished(StopReason::Converged);
        } else if self.stats.iterations >= self.criteria.max_iterations {
            self.phase = Phase::Finished(StopReason::Completed);
        }

        Ok(())
    }
}

impl<S: Scalar> Recurrence<S> {
    /// The state before the first iteration.
    fn new() -> Self {
        Self {
            beta: S::ZERO,
            previous_beta: S::ZERO,
            pending: S::ZERO,
            epsilon: S::ZERO,
            cosine: -S::ONE,
            sine: S::ZERO,
            phi: S::ZERO,
            flipped: false,
        }
    }
}

/// Overwrites the older of the two direction slots with the new direction
/// `(v - epsilon_old w_older - delta w_newer) / gamma` and makes it the newest.
fn update_direction<S: Scalar>(
    workspace: &mut MinresWorkspace<'_, S>,
    state: &mut Recurrence<S>,
    gamma: S,
    delta: S,
    previous_epsilon: S,
) {
    let (older, newer) = if state.flipped {
        (
            &mut *workspace.second_direction,
            &*workspace.first_direction,
        )
    } else {
        (
            &mut *workspace.first_direction,
            &*workspace.second_direction,
        )
    };
    let inverse = S::ONE / gamma;

    for ((target, &newest), &lanczos) in older.iter_mut().zip(newer).zip(&*workspace.lanczos) {
        *target = inverse * (lanczos - previous_epsilon * *target - delta * newest);
    }

    state.flipped = !state.flipped;
}

/// Returns the direction slot that holds the newest direction.
fn newest_direction<'w, S>(workspace: &'w MinresWorkspace<'_, S>, flipped: bool) -> &'w [S] {
    if flipped {
        workspace.first_direction
    } else {
        workspace.second_direction
    }
}

/// Returns the square root of an inner product with the preconditioner, which must not be
/// negative.
///
/// # Errors
///
/// Returns [`Error::NotPositiveDefinite`] if it is negative or not finite.
fn positive_sqrt<S: Scalar>(value: S) -> Result<S, Error> {
    if value >= S::ZERO && value.is_finite() {
        Ok(value.sqrt())
    } else {
        Err(Error::NotPositiveDefinite)
    }
}

/// Checks that the right-hand side, the iterate and the workspace fit the operator.
fn check_shapes<S, A: LinearOperator<S>>(
    operator: &A,
    rhs: &[S],
    x: &[S],
    workspace: &MinresWorkspace<'_, S>,
) -> Result<(), Error>
where
    S: Scalar,
{
    let dim = operator.dim();

    ensure_len(dim, rhs.len())?;
    ensure_len(dim, x.len())?;
    ensure_len(dim, workspace.dim())?;
    tempering_core::ensure_capacity(operator.scratch_len(), workspace.scratch.len())?;

    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
