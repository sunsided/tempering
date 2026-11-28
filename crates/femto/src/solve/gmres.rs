//! Restarted GMRES for general operators, resumable and budgeted.

use crate::operator::LinearOperator;
use crate::{Error, Scalar, ensure_len};
use tempering_core::{Budget, Progress, Scratch, StopReason, Work};

use crate::solve::preconditioner::Preconditioner;
use crate::solve::vector::{axpy, dot, norm};
use crate::solve::{Criteria, ResidualStats};

/// What starting a cycle costs: one operator application for the true residual.
const CYCLE_COST: Work = Work::new(0, 1, 1);

/// What one inner iteration costs: one step and one operator application.
const ITERATION_COST: Work = Work::new(1, 1, 1);

/// Work memory for one [`Gmres`] solve with restart length `m`: `m + 1` basis vectors, one
/// preconditioned vector, the Hessenberg matrix and the Givens rotations, carved from one
/// caller buffer.
#[derive(Debug)]
pub struct GmresWorkspace<'a, S> {
    /// The Arnoldi basis, `m + 1` vectors of `dim` entries back to back.
    basis: &'a mut [S],
    /// The preconditioned basis vector of the current iteration, and the correction at the
    /// end of a cycle.
    preconditioned: &'a mut [S],
    /// The upper Hessenberg matrix, column after column, `m + 1` entries per column.
    hessenberg: &'a mut [S],
    /// Cosines of the Givens rotations, one per column.
    cosines: &'a mut [S],
    /// Sines of the Givens rotations, one per column.
    sines: &'a mut [S],
    /// The rotated right-hand side of the least-squares problem, `m + 1` entries.
    rotated: &'a mut [S],
    /// Scratch handed to the operator.
    scratch: &'a mut [S],
    /// Number of unknowns.
    dim: usize,
    /// The restart length `m`.
    restart: usize,
}

impl<'a, S: Scalar> GmresWorkspace<'a, S> {
    /// Returns the buffer length a solve with `dim` unknowns and restart length `restart`
    /// needs: `(restart + 2) * dim` for the vectors, `(restart + 1) * (restart + 3)` for the
    /// small dense part, plus `operator_scratch`.
    #[must_use]
    pub const fn required_len(dim: usize, restart: usize, operator_scratch: usize) -> usize {
        (restart + 2) * dim + (restart + 1) * (restart + 3) + operator_scratch
    }

    /// Splits `buffer` for a solve of `operator` with restart length `restart`.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if
    /// `restart` is zero, and [`tempering_core::Error::WorkspaceTooSmall`] if the buffer is
    /// shorter than [`required_len`](Self::required_len).
    pub fn for_operator<A: LinearOperator<S>>(
        buffer: &'a mut [S],
        operator: &A,
        restart: usize,
    ) -> Result<Self, Error> {
        if restart == 0 {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        let (dim, extra) = (operator.dim(), operator.scratch_len());
        tempering_core::ensure_capacity(Self::required_len(dim, restart, extra), buffer.len())?;

        let rest = Scratch::new(buffer);
        let (basis, rest) = rest.take((restart + 1) * dim)?;
        let (preconditioned, rest) = rest.take(dim)?;
        let (hessenberg, rest) = rest.take((restart + 1) * restart)?;
        let (cosines, rest) = rest.take(restart)?;
        let (sines, rest) = rest.take(restart)?;
        let (rotated, rest) = rest.take(restart + 1)?;
        let (scratch, _) = rest.take(extra)?;

        Ok(Self {
            basis,
            preconditioned,
            hessenberg,
            cosines,
            sines,
            rotated,
            scratch,
            dim,
            restart,
        })
    }

    /// The restart length.
    #[must_use]
    pub const fn restart(&self) -> usize {
        self.restart
    }

    /// Returns entry `(row, column)` of the Hessenberg matrix mutably.
    fn h(&mut self, row: usize, column: usize) -> &mut S {
        &mut self.hessenberg[column * (self.restart + 1) + row]
    }
}

/// Where a solve stands between two calls of [`Gmres::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Phase {
    /// The next call starts a cycle: it forms the true residual.
    CycleStart,
    /// Inside a cycle; the value is the number of basis vectors built so far, minus one.
    Inner(usize),
    /// The solve ended for the given reason.
    Finished(StopReason),
}

/// A restarted GMRES(m) solve with right preconditioning, for operators without symmetry.
///
/// Each cycle builds an orthonormal Krylov basis of at most `m` vectors with modified
/// Gram-Schmidt and minimizes the true residual over it; then the solution is updated and
/// the next cycle restarts from the new residual. Right preconditioning (`A M^-1 y = b`,
/// `x = M^-1 y`) keeps the monitored residual that of the original system. Memory grows
/// with `m`; convergence slows when `m` is too small for the problem.
///
/// Use it for operators that are not symmetric: convection-diffusion, follower loads, or
/// the Jacobians of non-conservative forces. For symmetric operators
/// [`ConjugateGradient`](crate::solve::ConjugateGradient) or [`Minres`](crate::solve::Minres) are
/// cheaper.
///
/// # Budgets
///
/// One operator application is one work unit and one evaluation; an inner iteration is
/// also one step, a cycle start is not. A solve interrupted by its budget resumes exactly
/// where it stopped.
///
/// # Examples
///
/// ```
/// use femto::solve::preconditioner::Identity;
/// use femto::solve::{Criteria, CsrView, Gmres, GmresWorkspace};
///
/// // A non-symmetric matrix.
/// let matrix = CsrView::new(&[0_u32, 2, 4], &[0, 1, 0, 1], &[2.0_f64, 1.0, -1.0, 3.0])?;
/// let mut x = [0.0; 2];
/// let mut buffer = [0.0; GmresWorkspace::<f64>::required_len(2, 2, 0)];
/// let mut workspace = GmresWorkspace::for_operator(&mut buffer, &matrix, 2)?;
/// let mut solver = Gmres::new(Criteria::relative(1e-12))?;
///
/// solver.solve(&matrix, &Identity, &[3.0, 2.0], &mut x, &mut workspace)?;
///
/// assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), femto::solve::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::GmresParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct Gmres<S> {
    /// When to stop.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// Statistics gathered so far; `residual` is the least-squares estimate.
    stats: ResidualStats<S>,
    /// Number of cycles started.
    cycles: u32,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> Gmres<S> {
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
            phase: Phase::CycleStart,
            stats: ResidualStats::new(),
            cycles: 0,
            spent: Work::ZERO,
        })
    }

    /// Residual statistics of the solve so far. `initial_residual` is that of the first
    /// cycle.
    #[must_use]
    pub const fn stats(&self) -> &ResidualStats<S> {
        &self.stats
    }

    /// Number of cycles started, the first included.
    #[must_use]
    pub const fn cycles(&self) -> u32 {
        self.cycles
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
    pub const fn reset(&mut self) {
        self.phase = Phase::CycleStart;
        self.stats = ResidualStats::new();
        self.cycles = 0;
        self.spent = Work::ZERO;
    }

    /// Runs the solve for as long as `budget` allows.
    ///
    /// Stops with [`StopReason::Converged`], [`StopReason::Completed`] (the iteration
    /// limit, counted in inner iterations over all cycles) or
    /// [`StopReason::BudgetExhausted`].
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `rhs`, `x` or the workspace does not match the
    ///   operator, and a workspace error if the operator's scratch does not fit.
    /// - [`Error::NotPositiveDefinite`] if a non-finite number appears (the name is shared
    ///   with the other solvers; GMRES needs no definiteness).
    /// - Any error of the operator or the preconditioner.
    pub fn advance<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        rhs: &[S],
        x: &mut [S],
        workspace: &mut GmresWorkspace<'_, S>,
        budget: &mut Budget,
    ) -> Result<Progress, Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        check_shapes(operator, rhs, x, workspace)?;

        if let Phase::Inner(column) = self.phase {
            ensure_inside_cycle(column, workspace.restart)?;
        }

        let mut spent = Work::ZERO;

        loop {
            let cost = match self.phase {
                Phase::Finished(reason) => return Ok(Progress::new(spent, reason)),
                Phase::CycleStart => CYCLE_COST,
                Phase::Inner(_) => ITERATION_COST,
            };

            if budget.charge(cost).is_err() {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }

            spent = spent.saturating_add(cost);
            self.spent = self.spent.saturating_add(cost);

            match self.phase {
                Phase::CycleStart => self.start_cycle(operator, rhs, x, workspace)?,
                Phase::Inner(column) => {
                    self.iterate(operator, preconditioner, column, x, workspace)?;
                }
                Phase::Finished(_) => {}
            }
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
        workspace: &mut GmresWorkspace<'_, S>,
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

    /// Forms the true residual, normalizes it into the first basis vector and checks it.
    fn start_cycle<A: LinearOperator<S>>(
        &mut self,
        operator: &A,
        rhs: &[S],
        x: &[S],
        workspace: &mut GmresWorkspace<'_, S>,
    ) -> Result<(), Error> {
        let dim = workspace.dim;
        let (first, _) = workspace.basis.split_at_mut(dim);

        operator.apply(x, first, workspace.scratch)?;

        for (entry, &load) in first.iter_mut().zip(rhs) {
            *entry = load - *entry;
        }

        let residual = norm(first);

        if self.cycles == 0 {
            self.stats.rhs_norm = norm(rhs);
            self.stats.initial_residual = residual;
        }

        self.cycles += 1;
        self.stats.residual = residual;
        workspace.rotated.fill(S::ZERO);
        workspace.rotated[0] = residual;

        if self.finished(residual)? {
            return Ok(());
        }

        let inverse = S::ONE / residual;

        for entry in first.iter_mut() {
            *entry *= inverse;
        }

        self.phase = Phase::Inner(0);

        Ok(())
    }

    /// Extends the basis by one vector, rotates the new Hessenberg column, and ends the
    /// cycle if it converged, broke down or is full.
    fn iterate<A, M>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        column: usize,
        x: &mut [S],
        workspace: &mut GmresWorkspace<'_, S>,
    ) -> Result<(), Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        let breakdown = arnoldi_step(operator, preconditioner, column, workspace)?;
        let residual = rotate_column(workspace, column);

        self.stats.iterations += 1;
        self.stats.residual = residual;

        let full = column + 1 == workspace.restart;
        let done = self.finished(residual)?;

        if done || breakdown || full {
            update_solution(preconditioner, column + 1, x, workspace)?;

            if !done {
                self.phase = Phase::CycleStart;
            }
        } else {
            self.phase = Phase::Inner(column + 1);
        }

        Ok(())
    }

    /// Ends the solve if `residual` meets the tolerance or the iteration limit is reached,
    /// and returns `true` if it did.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if the residual is not finite.
    fn finished(&mut self, residual: S) -> Result<bool, Error> {
        if !residual.is_finite() {
            return Err(Error::NotPositiveDefinite);
        }

        if residual <= self.criteria.threshold(self.stats.rhs_norm) {
            self.phase = Phase::Finished(StopReason::Converged);
        } else if self.stats.iterations >= self.criteria.max_iterations {
            self.phase = Phase::Finished(StopReason::Completed);
        }

        Ok(matches!(self.phase, Phase::Finished(_)))
    }
}

/// Builds basis vector `column + 1` from `A M^-1 v_column` by modified Gram-Schmidt and
/// stores the coefficients in Hessenberg column `column`. Returns `true` on a lucky
/// breakdown: the new vector vanished, so the Krylov space is invariant and the cycle's
/// solution is exact.
fn arnoldi_step<S, A, M>(
    operator: &A,
    preconditioner: &M,
    column: usize,
    workspace: &mut GmresWorkspace<'_, S>,
) -> Result<bool, Error>
where
    S: Scalar,
    A: LinearOperator<S>,
    M: Preconditioner<S>,
{
    let dim = workspace.dim;

    preconditioner.apply(
        &workspace.basis[column * dim..(column + 1) * dim],
        workspace.preconditioned,
    )?;

    let (done, rest) = workspace.basis.split_at_mut((column + 1) * dim);
    let next = &mut rest[..dim];

    operator.apply(workspace.preconditioned, next, workspace.scratch)?;

    for (row, previous) in done.chunks_exact(dim).enumerate() {
        let coefficient = dot(next, previous);

        axpy(-coefficient, previous, next);
        workspace.hessenberg[column * (workspace.restart + 1) + row] = coefficient;
    }

    let length = norm(next);

    *workspace.h(column + 1, column) = length;

    if !length.is_finite() {
        return Err(Error::NotPositiveDefinite);
    }

    if length == S::ZERO {
        return Ok(true);
    }

    let inverse = S::ONE / length;

    for entry in &mut workspace.basis[(column + 1) * dim..(column + 2) * dim] {
        *entry *= inverse;
    }

    Ok(false)
}

/// Applies the previous rotations to Hessenberg column `column`, forms the rotation that
/// eliminates its sub-diagonal entry, applies it to the rotated right-hand side, and
/// returns the new residual estimate.
fn rotate_column<S: Scalar>(workspace: &mut GmresWorkspace<'_, S>, column: usize) -> S {
    for row in 0..column {
        let (cosine, sine) = (workspace.cosines[row], workspace.sines[row]);
        let upper = *workspace.h(row, column);
        let lower = *workspace.h(row + 1, column);

        *workspace.h(row, column) = cosine * upper + sine * lower;
        *workspace.h(row + 1, column) = -sine * upper + cosine * lower;
    }

    let diagonal = *workspace.h(column, column);
    let below = *workspace.h(column + 1, column);
    let radius = (diagonal * diagonal + below * below).sqrt().max(S::EPSILON);
    let (cosine, sine) = (diagonal / radius, below / radius);

    workspace.cosines[column] = cosine;
    workspace.sines[column] = sine;
    *workspace.h(column, column) = radius;
    *workspace.h(column + 1, column) = S::ZERO;

    let carried = workspace.rotated[column];

    workspace.rotated[column] = cosine * carried;
    workspace.rotated[column + 1] = -sine * carried;

    workspace.rotated[column + 1].abs()
}

/// Solves the triangular least-squares system of the first `size` columns and adds
/// `M^-1 V y` to `x`.
fn update_solution<S, M>(
    preconditioner: &M,
    size: usize,
    x: &mut [S],
    workspace: &mut GmresWorkspace<'_, S>,
) -> Result<(), Error>
where
    S: Scalar,
    M: Preconditioner<S>,
{
    back_substitute(workspace, size);

    let dim = workspace.dim;
    let (vectors, _) = workspace.basis.split_at(size * dim);
    let combination = &mut *workspace.preconditioned;

    combination.fill(S::ZERO);

    for (vector, &coefficient) in vectors.chunks_exact(dim).zip(&*workspace.rotated) {
        axpy(coefficient, vector, combination);
    }

    let (_, spare) = workspace.basis.split_at_mut(size * dim);
    let correction = &mut spare[..dim];

    preconditioner.apply(workspace.preconditioned, correction)?;
    axpy(S::ONE, correction, x);

    Ok(())
}

/// Overwrites the first `size` entries of the rotated right-hand side with the solution of
/// the upper triangular system in the Hessenberg matrix.
fn back_substitute<S: Scalar>(workspace: &mut GmresWorkspace<'_, S>, size: usize) {
    for row in (0..size).rev() {
        let mut value = workspace.rotated[row];

        for column in row + 1..size {
            value -= *workspace.h(row, column) * workspace.rotated[column];
        }

        workspace.rotated[row] = value / *workspace.h(row, row);
    }
}

/// Checks that the right-hand side, the iterate and the workspace fit the operator.
fn check_shapes<S: Scalar, A: LinearOperator<S>>(
    operator: &A,
    rhs: &[S],
    x: &[S],
    workspace: &GmresWorkspace<'_, S>,
) -> Result<(), Error> {
    let dim = operator.dim();

    ensure_len(dim, rhs.len())?;
    ensure_len(dim, x.len())?;
    ensure_len(dim, workspace.dim)?;
    tempering_core::ensure_capacity(operator.scratch_len(), workspace.scratch.len())?;

    Ok(())
}

/// Checks that a solve restored inside a cycle fits the restart length of the workspace
/// it continues with.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if the cycle has already built `column + 1` basis
/// vectors and the workspace holds fewer than `column + 2`.
const fn ensure_inside_cycle(column: usize, restart: usize) -> Result<(), Error> {
    if column >= restart {
        return Err(Error::DimensionMismatch {
            expected: column + 1,
            provided: restart,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
