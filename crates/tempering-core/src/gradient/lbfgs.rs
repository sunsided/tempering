//! A resumable, budgeted limited-memory BFGS minimizer with optional box constraints.

mod memory;
#[cfg(test)]
mod tests;

use crate::{Budget, Progress, Scratch, StopReason, Work};

use crate::gradient::bounds::projected_gradient_norm;
use crate::gradient::error::ensure_len;
use crate::gradient::vector::{dot, norm};
use crate::gradient::{Bounds, Differentiable, Error, Float};

use memory::{Memory, Pairs};

/// What one evaluation of value and gradient costs.
const EVALUATION: Work = Work::new(0, 1, 1);

/// What the first trial point of an iteration costs: an evaluation plus the iteration.
const ITERATION: Work = Work::new(1, 1, 1);

/// Fraction of the initial slope magnitude the slope at a trial point may keep for the
/// gradient test of the line search to accept it.
const CURVATURE: f64 = 0.9;

/// Parameters of an [`Lbfgs`] minimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsConfig<F> {
    /// Number of curvature pairs kept. Five to twenty is typical; at least one.
    pub memory: usize,
    /// The run converges when the largest entry of the projected gradient is at most
    /// `max(absolute, relative * initial value of the same measure)`.
    pub absolute: F,
    /// See [`absolute`](Self::absolute).
    pub relative: F,
    /// Number of accepted steps after which the run stops with [`StopReason::Completed`].
    pub max_iterations: u32,
    /// The Armijo constant: a trial point is accepted if it lowers the function by at least
    /// `sufficient_decrease` times the decrease the gradient predicts for it.
    pub sufficient_decrease: F,
    /// Number of halvings of one step before the search restarts along steepest descent,
    /// and, if that fails too, gives up with [`Error::LineSearchFailed`].
    pub max_backtracks: u32,
    /// Relative accuracy to which values of the function are trusted.
    ///
    /// Close to a minimum the decrease of a step drops below the rounding error of the
    /// value. A trial point whose value is within `value_resolution * |value|` of the
    /// current one is therefore judged by its slope: it is accepted if the slope along the
    /// step has shrunk to at most 90 % of its magnitude at the current point. Zero disables
    /// this test.
    pub value_resolution: F,
    /// Length of the very first trial step, which follows the steepest descent direction.
    /// Later steps are scaled by the curvature the run has seen.
    pub initial_step: F,
}

impl<F: Float> LbfgsConfig<F> {
    /// A configuration with the given absolute tolerance and common defaults: eight pairs, no
    /// relative tolerance, 1000 steps, Armijo constant `1e-4`, 40 halvings, a value
    /// resolution of the square root of the machine epsilon and a first step of length one.
    #[must_use]
    pub fn new(absolute: F) -> Self {
        Self {
            memory: 8,
            absolute,
            relative: F::ZERO,
            max_iterations: 1000,
            sufficient_decrease: F::from_f64(1e-4),
            max_backtracks: 40,
            value_resolution: F::EPSILON.sqrt(),
            initial_step: F::ONE,
        }
    }

    /// Returns `true` if every parameter is in its valid range.
    fn is_valid(&self) -> bool {
        let non_negative = [self.absolute, self.relative, self.value_resolution];

        self.memory > 0
            && non_negative
                .iter()
                .all(|value| value.is_finite() && *value >= F::ZERO)
            && self.sufficient_decrease > F::ZERO
            && self.sufficient_decrease < F::ONE
            && self.initial_step.is_finite()
            && self.initial_step > F::ZERO
    }
}

/// Statistics of an [`Lbfgs`] run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsStats<F> {
    /// Accepted steps.
    pub iterations: u32,
    /// Evaluations of value and gradient, saturating.
    pub evaluations: u32,
    /// Times the curvature memory was discarded because its direction did not descend or
    /// its line search failed.
    pub restarts: u32,
    /// Function value at the current iterate. NaN before the first evaluation.
    pub value: F,
    /// Largest entry of the projected gradient at the starting point.
    pub initial_gradient: F,
    /// Largest entry of the projected gradient at the current iterate.
    pub gradient: F,
}

/// Where a run stands between two calls of [`Lbfgs::advance`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase<F> {
    /// The starting point has to be evaluated.
    Start,
    /// A line search along the current direction is running.
    Search(Search<F>),
    /// The run ended for the given reason.
    Finished(StopReason),
}

/// The state of a backtracking line search.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Search<F> {
    /// Fraction of the direction to try next.
    length: F,
    /// Halvings so far.
    backtracks: u32,
    /// `true` until the first trial point of the iteration has been evaluated; that trial
    /// is charged as the iteration.
    fresh: bool,
    /// `true` if the direction is steepest descent, after which a failed search is final.
    steepest: bool,
}

impl<F: Float> Search<F> {
    /// A search starting at the full step.
    const fn new(fresh: bool, steepest: bool) -> Self {
        Self {
            length: F::ONE,
            backtracks: 0,
            fresh,
            steepest,
        }
    }
}

/// The pieces of the caller's workspace.
struct Parts<'w, F> {
    /// The gradient at the current iterate.
    gradient: &'w mut [F],
    /// The gradient at the trial point.
    trial_gradient: &'w mut [F],
    /// The search direction.
    direction: &'w mut [F],
    /// The trial point.
    trial: &'w mut [F],
    /// The curvature pairs.
    pairs: Pairs<'w, F>,
    /// Scratch for the function.
    scratch: &'w mut [F],
}

/// Limited-memory BFGS: a quasi-Newton minimizer that needs gradients only, resumable and
/// budgeted.
///
/// Each iteration turns the gradient into a direction with the two-loop recursion over the
/// last [`memory`](LbfgsConfig::memory) steps, then backtracks along it until the function
/// decreases enough:
///
/// ```mermaid
/// stateDiagram-v2
///     [*] --> Start
///     Start --> Finished: converged at the start
///     Start --> Search: 1 evaluation
///     Search --> Search: rejected, halve the step
///     Search --> Search: accepted, new direction
///     Search --> Finished: converged or iteration limit
///     Finished --> Start: reset
/// ```
///
/// # Box constraints
///
/// [`advance_bounded`](Self::advance_bounded) keeps every iterate inside a [`Bounds`] box.
/// Unknowns that sit on a bound their gradient pushes against are frozen for the
/// direction, the trial point is projected into the box, and convergence is measured on
/// the projected gradient `clamp(x - g) - x`. This is projected L-BFGS, simpler than
/// L-BFGS-B: it finds the same stationary points, with more iterations when many bounds
/// change between active and inactive.
///
/// # Budget
///
/// Every evaluation of value and gradient costs one evaluation and one work unit; the first
/// trial point of each iteration also costs one step, so [`Budget::Steps`] limits
/// iterations. [`advance`](Self::advance) stops before the evaluation that does not fit and
/// resumes in the same place: the iterates do not depend on how the budget is sliced. The
/// two-loop recursion, `O(memory * dim)`, is not charged.
///
/// # Robustness
///
/// - Points where the function returns NaN or an infinity count as rejected trials.
/// - A pair whose curvature `s.y` is not positive is not stored.
/// - If the direction does not descend or its search fails, the memory is discarded and
///   the search restarts along steepest descent; only a failure there is an error.
///
/// # Examples
///
/// ```
/// use tempering_core::{Budget, StopReason};
/// use tempering_core::gradient::{Differentiable, Lbfgs, LbfgsConfig};
///
/// /// `(x0 - 1)^2 + 10 (x1 + 2)^2`.
/// struct Bowl;
///
/// impl Differentiable<f64> for Bowl {
///     fn dim(&self) -> usize {
///         2
///     }
///
///     fn value(&self, x: &[f64], _: &mut [f64]) -> f64 {
///         (x[0] - 1.0).powi(2) + 10.0 * (x[1] + 2.0).powi(2)
///     }
///
///     fn gradient(&self, x: &[f64], g: &mut [f64], s: &mut [f64]) -> f64 {
///         g[0] = 2.0 * (x[0] - 1.0);
///         g[1] = 20.0 * (x[1] + 2.0);
///         self.value(x, s)
///     }
/// }
///
/// let mut solver = Lbfgs::new(LbfgsConfig::new(1e-10))?;
/// let mut workspace = vec![0.0; solver.workspace_len(&Bowl)];
/// let mut x = [0.0, 0.0];
///
/// let progress = solver.advance(&Bowl, &mut x, &mut workspace, &mut Budget::Evaluations(100))?;
///
/// assert_eq!(progress.stop, StopReason::Converged);
/// assert!((x[0] - 1.0).abs() < 1e-9 && (x[1] + 2.0).abs() < 1e-9);
/// # Ok::<(), tempering_core::gradient::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lbfgs<F> {
    /// Parameters of the run.
    config: LbfgsConfig<F>,
    /// Progress across calls.
    phase: Phase<F>,
    /// Bookkeeping of the curvature pairs in the workspace.
    memory: Memory,
    /// Statistics so far.
    stats: LbfgsStats<F>,
}

impl<F: Float> Lbfgs<F> {
    /// Creates a minimizer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidParameter`], wrapped in [`Error::Core`], if the
    /// memory is zero, a tolerance is negative or not finite, the Armijo constant is not in
    /// `(0, 1)` or the initial step is not positive and finite.
    pub fn new(config: LbfgsConfig<F>) -> Result<Self, Error> {
        if !config.is_valid() {
            return Err(Error::Core(crate::Error::InvalidParameter));
        }

        Ok(Self {
            config,
            phase: Phase::Start,
            memory: Memory::new(config.memory),
            stats: Self::fresh_stats(),
        })
    }

    /// Statistics of a run that has not started.
    const fn fresh_stats() -> LbfgsStats<F> {
        LbfgsStats {
            iterations: 0,
            evaluations: 0,
            restarts: 0,
            value: F::NAN,
            initial_gradient: F::ZERO,
            gradient: F::ZERO,
        }
    }

    /// The parameters of the run.
    #[must_use]
    pub const fn config(&self) -> &LbfgsConfig<F> {
        &self.config
    }

    /// Statistics of the run so far.
    #[must_use]
    pub const fn stats(&self) -> &LbfgsStats<F> {
        &self.stats
    }

    /// Returns the workspace length a run on `function` needs:
    /// `(4 + 2 * memory) * dim + 2 * memory` entries plus the function's scratch.
    #[must_use]
    pub fn workspace_len<P: Differentiable<F>>(&self, function: &P) -> usize {
        let pairs = self.config.memory;

        (4 + 2 * pairs) * function.dim() + 2 * pairs + function.scratch_len()
    }

    /// Forgets the current run so that the next [`advance`](Self::advance) starts a new one
    /// from whatever `x` it is given.
    pub const fn reset(&mut self) {
        self.phase = Phase::Start;
        self.memory.clear();
        self.stats = Self::fresh_stats();
    }

    /// Starts over like [`reset`](Self::reset) but keeps the statistics of the finished run
    /// readable until the next run begins.
    pub(crate) const fn reset_keeping_stats(&mut self) {
        self.phase = Phase::Start;
        self.memory.clear();
    }

    /// Minimizes `function` without bounds for as long as `budget` allows.
    ///
    /// `x` holds the starting point on the first call and the current iterate afterwards;
    /// `x` and `workspace` must be left untouched between calls. The returned [`Progress`]
    /// reports the work of this call and why it stopped: [`StopReason::Converged`],
    /// [`StopReason::Completed`] (iteration limit) or [`StopReason::BudgetExhausted`].
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionMismatch`] if `x` does not have [`dim`](Differentiable::dim)
    ///   entries.
    /// - A wrapped [`WorkspaceTooSmall`](crate::Error::WorkspaceTooSmall) if
    ///   `workspace` is shorter than [`workspace_len`](Self::workspace_len).
    /// - [`Error::NonFinite`] if value or gradient are not finite at the starting point.
    /// - [`Error::LineSearchFailed`] if not even a steepest descent step lowers the
    ///   function.
    pub fn advance<P: Differentiable<F>>(
        &mut self,
        function: &P,
        x: &mut [F],
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        self.run(function, None, x, workspace, budget)
    }

    /// Minimizes `function` inside `bounds` for as long as `budget` allows.
    ///
    /// The starting point is projected into the box first. Otherwise this is
    /// [`advance`](Self::advance); pass the same bounds on every call of a run.
    ///
    /// # Errors
    ///
    /// The same as [`advance`](Self::advance), plus [`Error::DimensionMismatch`] if the
    /// bounds are for a different number of unknowns.
    pub fn advance_bounded<P: Differentiable<F>>(
        &mut self,
        function: &P,
        bounds: &Bounds<'_, F>,
        x: &mut [F],
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        ensure_len(function.dim(), bounds.len())?;

        self.run(function, Some(bounds), x, workspace, budget)
    }

    /// The state machine behind both entry points.
    fn run<P: Differentiable<F>>(
        &mut self,
        function: &P,
        bounds: Option<&Bounds<'_, F>>,
        x: &mut [F],
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        ensure_len(function.dim(), x.len())?;

        let mut parts = self.split(function, workspace)?;
        let mut spent = Work::ZERO;

        loop {
            let cost = match self.phase {
                Phase::Finished(reason) => return Ok(Progress::new(spent, reason)),
                Phase::Search(search) if search.fresh => ITERATION,
                Phase::Start | Phase::Search(_) => EVALUATION,
            };

            if budget.charge(cost).is_err() {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }

            spent = spent.saturating_add(cost);
            self.stats.evaluations = self.stats.evaluations.saturating_add(1);

            match self.phase {
                Phase::Start => {
                    self.stats = Self::fresh_stats();
                    self.stats.evaluations = 1;
                    self.start(function, bounds, x, &mut parts)?;
                }
                Phase::Search(search) => self.trial(function, bounds, x, &mut parts, search)?,
                Phase::Finished(_) => {}
            }
        }
    }

    /// Carves the workspace into its parts.
    fn split<'w, P: Differentiable<F>>(
        &self,
        function: &P,
        workspace: &'w mut [F],
    ) -> Result<Parts<'w, F>, Error> {
        let dim = function.dim();
        let pairs = self.config.memory;
        crate::ensure_capacity(self.workspace_len(function), workspace.len())?;

        let rest = Scratch::new(workspace);
        let (gradient, rest) = rest.take(dim)?;
        let (trial_gradient, rest) = rest.take(dim)?;
        let (direction, rest) = rest.take(dim)?;
        let (trial, rest) = rest.take(dim)?;
        let (s, rest) = rest.take(pairs * dim)?;
        let (y, rest) = rest.take(pairs * dim)?;
        let (rho, rest) = rest.take(pairs)?;
        let (alpha, rest) = rest.take(pairs)?;

        Ok(Parts {
            gradient,
            trial_gradient,
            direction,
            trial,
            pairs: Pairs { s, y, rho, alpha },
            scratch: rest.into_rest(),
        })
    }

    /// Evaluates the starting point and sets up the first search.
    fn start<P: Differentiable<F>>(
        &mut self,
        function: &P,
        bounds: Option<&Bounds<'_, F>>,
        x: &mut [F],
        parts: &mut Parts<'_, F>,
    ) -> Result<(), Error> {
        if let Some(bounds) = bounds {
            bounds.project(x);
        }

        let value = function.gradient(x, parts.gradient, parts.scratch);

        if !value.is_finite() || !parts.gradient.iter().all(|g| g.is_finite()) {
            return Err(Error::NonFinite);
        }

        let measure = projected_gradient_norm(bounds, x, parts.gradient);

        self.stats.value = value;
        self.stats.initial_gradient = measure;
        self.stats.gradient = measure;

        if self.is_converged(measure) {
            self.phase = Phase::Finished(StopReason::Converged);
        } else {
            let steepest = self.choose_direction(bounds, x, parts);
            self.phase = Phase::Search(Search::new(true, steepest));
        }

        Ok(())
    }

    /// Evaluates one trial point of the line search and decides it.
    fn trial<P: Differentiable<F>>(
        &mut self,
        function: &P,
        bounds: Option<&Bounds<'_, F>>,
        x: &mut [F],
        parts: &mut Parts<'_, F>,
        search: Search<F>,
    ) -> Result<(), Error> {
        place_trial(bounds, x, parts.direction, search.length, parts.trial);

        let value = function.gradient(parts.trial, parts.trial_gradient, parts.scratch);

        if self.accepts(x, parts, value) {
            self.take_step(bounds, x, parts, value);
            return Ok(());
        }

        self.phase = Phase::Search(self.backtrack(bounds, x, parts, search)?);

        Ok(())
    }

    /// Returns `true` if the trial point in `parts` with `value` passes the line search.
    fn accepts(&self, x: &[F], parts: &Parts<'_, F>, value: F) -> bool {
        let finite = value.is_finite() && parts.trial_gradient.iter().all(|g| g.is_finite());

        if !finite {
            return false;
        }

        let predicted = predicted_change(x, parts.trial, parts.gradient);

        if predicted >= F::ZERO {
            return false;
        }

        let current = self.stats.value;

        if value <= current + self.config.sufficient_decrease * predicted {
            return true;
        }

        let resolution = self.config.value_resolution * current.abs();

        (value - current).abs() <= resolution && self.slope_has_shrunk(x, parts)
    }

    /// The gradient test for trial points whose value cannot be told apart from the
    /// current one: has the slope along the step shrunk to at most 90 % of its magnitude?
    fn slope_has_shrunk(&self, x: &[F], parts: &Parts<'_, F>) -> bool {
        let start = predicted_change(x, parts.trial, parts.gradient);
        let end = predicted_change(x, parts.trial, parts.trial_gradient);

        self.config.value_resolution > F::ZERO && end.abs() <= F::from_f64(CURVATURE) * start.abs()
    }

    /// Makes the accepted trial point the current iterate and prepares the next search.
    fn take_step(
        &mut self,
        bounds: Option<&Bounds<'_, F>>,
        x: &mut [F],
        parts: &mut Parts<'_, F>,
        value: F,
    ) {
        for ((step, &new), old) in parts
            .direction
            .iter_mut()
            .zip(parts.trial.iter())
            .zip(x.iter_mut())
        {
            *step = new - *old;
            *old = new;
        }

        for (change, &new) in parts.gradient.iter_mut().zip(parts.trial_gradient.iter()) {
            *change = new - *change;
        }

        self.memory
            .push(&mut parts.pairs, parts.direction, parts.gradient);
        parts.gradient.copy_from_slice(parts.trial_gradient);

        let measure = projected_gradient_norm(bounds, x, parts.gradient);

        self.stats.iterations = self.stats.iterations.saturating_add(1);
        self.stats.value = value;
        self.stats.gradient = measure;

        self.phase = if self.is_converged(measure) {
            Phase::Finished(StopReason::Converged)
        } else if self.stats.iterations >= self.config.max_iterations {
            Phase::Finished(StopReason::Completed)
        } else {
            let steepest = self.choose_direction(bounds, x, parts);
            Phase::Search(Search::new(true, steepest))
        };
    }

    /// Halves the step, or restarts along steepest descent once the halvings are used up.
    fn backtrack(
        &mut self,
        bounds: Option<&Bounds<'_, F>>,
        x: &[F],
        parts: &mut Parts<'_, F>,
        search: Search<F>,
    ) -> Result<Search<F>, Error> {
        if search.backtracks < self.config.max_backtracks {
            return Ok(Search {
                length: search.length * F::from_f64(0.5),
                backtracks: search.backtracks + 1,
                fresh: false,
                steepest: search.steepest,
            });
        }

        if search.steepest {
            return Err(Error::LineSearchFailed);
        }

        self.restart(bounds, x, parts);

        Ok(Search::new(false, true))
    }

    /// Discards the curvature memory and points the direction down the gradient.
    fn restart(&mut self, bounds: Option<&Bounds<'_, F>>, x: &[F], parts: &mut Parts<'_, F>) {
        self.memory.clear();
        self.stats.restarts = self.stats.restarts.saturating_add(1);
        steepest_descent(
            bounds,
            x,
            parts.gradient,
            parts.direction,
            self.initial_scale(parts.gradient),
        );
    }

    /// Writes the next search direction into `parts.direction` and returns `true` if it is
    /// steepest descent.
    fn choose_direction(
        &mut self,
        bounds: Option<&Bounds<'_, F>>,
        x: &[F],
        parts: &mut Parts<'_, F>,
    ) -> bool {
        if self.memory.len() == 0 {
            steepest_descent(
                bounds,
                x,
                parts.gradient,
                parts.direction,
                self.initial_scale(parts.gradient),
            );
            return true;
        }

        steepest_descent(bounds, x, parts.gradient, parts.direction, F::ONE);
        self.memory.apply_inverse(&mut parts.pairs, parts.direction);
        mask_blocked(bounds, x, parts.gradient, parts.direction, -F::ONE);

        if dot(parts.direction, parts.gradient) < F::ZERO {
            return false;
        }

        self.restart(bounds, x, parts);

        true
    }

    /// The factor that turns the gradient into a first step of
    /// [`initial_step`](LbfgsConfig::initial_step) length.
    fn initial_scale(&self, gradient: &[F]) -> F {
        let length = norm(gradient);

        if length > F::ZERO {
            -self.config.initial_step / length
        } else {
            -F::ONE
        }
    }

    /// Returns `true` if a projected gradient of `measure` meets the tolerance.
    fn is_converged(&self, measure: F) -> bool {
        measure
            <= self
                .config
                .absolute
                .max(self.config.relative * self.stats.initial_gradient)
    }
}

/// Writes `factor * gradient` into `direction`, zeroing entries blocked by a bound.
fn steepest_descent<F: Float>(
    bounds: Option<&Bounds<'_, F>>,
    x: &[F],
    gradient: &[F],
    direction: &mut [F],
    factor: F,
) {
    direction.copy_from_slice(gradient);
    mask_blocked(bounds, x, gradient, direction, factor);
}

/// Multiplies every entry of `target` by `factor` and sets the entries of unknowns blocked
/// by a bound, judged by `gradient`, to zero.
///
/// Applied before the two-loop recursion (to freeze blocked unknowns in its input) and
/// after it (to negate the result into a descent direction and freeze them again).
fn mask_blocked<F: Float>(
    bounds: Option<&Bounds<'_, F>>,
    x: &[F],
    gradient: &[F],
    target: &mut [F],
    factor: F,
) {
    for (index, entry) in target.iter_mut().enumerate() {
        let blocked = bounds.is_some_and(|b| b.is_blocking(index, x[index], gradient[index]));

        *entry = if blocked { F::ZERO } else { factor * *entry };
    }
}

/// Writes the trial point `clamp(x + length * direction)` into `trial`.
fn place_trial<F: Float>(
    bounds: Option<&Bounds<'_, F>>,
    x: &[F],
    direction: &[F],
    length: F,
    trial: &mut [F],
) {
    crate::gradient::vector::copy_shifted(trial, x, length, direction);

    if let Some(bounds) = bounds {
        bounds.project(trial);
    }
}

/// The change of the function from `x` to `trial` that `gradient` predicts to first order.
fn predicted_change<F: Float>(x: &[F], trial: &[F], gradient: &[F]) -> F {
    x.iter()
        .zip(trial)
        .zip(gradient)
        .fold(F::ZERO, |sum, ((&from, &to), &slope)| {
            sum + slope * (to - from)
        })
}
