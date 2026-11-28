//! Gradient refinement of the continuous part of a state that annealing found.
//!
//! Annealing is good at the discrete decisions of a problem: which item goes where, which
//! edge exists, which room has which role. It is a poor way to settle continuous
//! parameters, which it can only jitter. The hybrid this module supports splits the work:
//!
//! ```mermaid
//! flowchart LR
//!     A[anneal: discrete and continuous moves] --> R[restore the best state]
//!     R --> G[Refinement: L-BFGS on the continuous parameters, discrete part frozen]
//!     G --> W[write the parameters back]
//!     W --> S[resync the annealer]
//!     S --> A
//! ```
//!
//! The problem implements [`Parameterized`]: it reads and writes its continuous parameters
//! as a flat vector, and as a [`Differentiable`] it evaluates its energy at any parameter
//! vector with the current discrete structure held fixed. Nothing here depends on
//! `tempering`: any state with that shape can be refined, including one that was never
//! annealed.
//!
//! After [`Refinement::advance`] has written the parameters back, the energy of the problem
//! has changed under the annealer's feet. Call `Annealer::resync` before annealing on.

use crate::{Budget, Progress, Scratch};

use crate::gradient::{Bounds, Differentiable, Error, Float, Lbfgs, LbfgsConfig, LbfgsStats};

/// A state with continuous parameters that can be read and written as one vector.
///
/// As a [`Differentiable`], `value(x)` is the energy the state would have with its
/// parameters replaced by `x` and everything else unchanged, and `gradient` is its
/// derivative with respect to `x`. [`dim`](Differentiable::dim) is the number of
/// parameters.
///
/// # Contract
///
/// - `read_parameters` followed by `write_parameters` with the same vector leaves the state
///   unchanged.
/// - After `write_parameters(x)`, the energy of the state equals `value(x)`.
pub trait Parameterized<F>: Differentiable<F> {
    /// Copies the current parameters into `out`, which has [`dim`](Differentiable::dim)
    /// entries.
    fn read_parameters(&self, out: &mut [F]);

    /// Replaces the parameters by `x` and updates every cache that depends on them.
    fn write_parameters(&mut self, x: &[F]);
}

/// Budgeted, resumable refinement of a [`Parameterized`] state with [`Lbfgs`].
///
/// The state is not touched while the minimization runs: L-BFGS evaluates the energy at
/// trial vectors through `&self`, and the parameters are written back once, when the run
/// finishes. A caller that has to stop early, for example at the end of a frame budget
/// it will not extend, takes the best point found so far with
/// [`write_current`](Self::write_current).
///
/// # Examples
///
/// ```
/// use tempering_core::{Budget, StopReason};
/// use tempering_core::gradient::{Differentiable, LbfgsConfig, Parameterized, Refinement};
///
/// /// A marker on a line, pulled toward three anchors by springs.
/// struct Marker {
///     position: f64,
/// }
///
/// impl Differentiable<f64> for Marker {
///     fn dim(&self) -> usize {
///         1
///     }
///
///     fn value(&self, x: &[f64], _: &mut [f64]) -> f64 {
///         [1.0, 2.0, 6.0].iter().map(|a| (x[0] - a).powi(2)).sum()
///     }
///
///     fn gradient(&self, x: &[f64], g: &mut [f64], s: &mut [f64]) -> f64 {
///         g[0] = [1.0, 2.0, 6.0].iter().map(|a| 2.0 * (x[0] - a)).sum();
///         self.value(x, s)
///     }
/// }
///
/// impl Parameterized<f64> for Marker {
///     fn read_parameters(&self, out: &mut [f64]) {
///         out[0] = self.position;
///     }
///
///     fn write_parameters(&mut self, x: &[f64]) {
///         self.position = x[0];
///     }
/// }
///
/// let mut marker = Marker { position: 0.0 };
/// let mut refinement = Refinement::new(LbfgsConfig::new(1e-12))?;
/// let mut workspace = vec![0.0; refinement.workspace_len(&marker)];
///
/// let progress = refinement.advance(&mut marker, &mut workspace, &mut Budget::Evaluations(50))?;
///
/// assert_eq!(progress.stop, StopReason::Converged);
/// assert!((marker.position - 3.0).abs() < 1e-12);
/// # Ok::<(), tempering_core::gradient::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Refinement<F> {
    /// The minimizer and its state.
    solver: Lbfgs<F>,
    /// `true` once the parameters of the current run have been read into the workspace.
    started: bool,
}

impl<F: Float> Refinement<F> {
    /// Creates a refinement with the given minimizer configuration.
    ///
    /// # Errors
    ///
    /// The same as [`Lbfgs::new`].
    pub fn new(config: LbfgsConfig<F>) -> Result<Self, Error> {
        Ok(Self {
            solver: Lbfgs::new(config)?,
            started: false,
        })
    }

    /// Returns the workspace length a refinement of `problem` needs: the parameter vector
    /// plus what [`Lbfgs`] needs.
    #[must_use]
    pub fn workspace_len<P: Differentiable<F>>(&self, problem: &P) -> usize {
        problem.dim() + self.solver.workspace_len(problem)
    }

    /// Statistics of the current or last run.
    #[must_use]
    pub const fn stats(&self) -> &LbfgsStats<F> {
        self.solver.stats()
    }

    /// Forgets a run in progress without writing anything back. The next
    /// [`advance`](Self::advance) reads the parameters afresh.
    pub const fn reset(&mut self) {
        self.solver.reset();
        self.started = false;
    }

    /// Refines the parameters of `problem` without bounds for as long as `budget` allows.
    ///
    /// The first call of a run reads the parameters. When the run finishes, converged or
    /// at its iteration limit, the refined parameters are written back and the next call
    /// starts a new run. `workspace` holds the run between calls and must be left untouched.
    ///
    /// # Errors
    ///
    /// The same as [`Lbfgs::advance`], with [`workspace_len`](Self::workspace_len) as the
    /// workspace length. After an error nothing has been written and the refinement is
    /// [`reset`](Self::reset).
    pub fn advance<P: Parameterized<F>>(
        &mut self,
        problem: &mut P,
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        self.run(problem, None, workspace, budget)
    }

    /// Refines the parameters of `problem` inside `bounds`.
    ///
    /// # Errors
    ///
    /// The same as [`Lbfgs::advance_bounded`].
    pub fn advance_bounded<P: Parameterized<F>>(
        &mut self,
        problem: &mut P,
        bounds: &Bounds<'_, F>,
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        self.run(problem, Some(bounds), workspace, budget)
    }

    /// Writes the best parameters of the run in progress into `problem` and ends the run.
    ///
    /// L-BFGS only ever accepts points that lower the energy, so the current iterate is the
    /// best one seen. Does nothing if no run is in progress.
    ///
    /// # Errors
    ///
    /// Returns a wrapped workspace error if `workspace` is shorter than the parameter
    /// vector.
    pub fn write_current<P: Parameterized<F>>(
        &mut self,
        problem: &mut P,
        workspace: &mut [F],
    ) -> Result<(), Error> {
        if !self.started {
            return Ok(());
        }

        let (parameters, _) = Scratch::new(workspace).take(problem.dim())?;
        problem.write_parameters(parameters);
        self.reset();

        Ok(())
    }

    /// Reads the parameters if needed, runs the minimizer and writes back when it is done.
    fn run<P: Parameterized<F>>(
        &mut self,
        problem: &mut P,
        bounds: Option<&Bounds<'_, F>>,
        workspace: &mut [F],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        crate::ensure_capacity(self.workspace_len(problem), workspace.len())?;

        let (parameters, rest) = Scratch::new(workspace).take(problem.dim())?;
        let rest = rest.into_rest();

        if !self.started {
            problem.read_parameters(parameters);
            self.started = true;
        }

        let outcome = match bounds {
            Some(bounds) => self
                .solver
                .advance_bounded(&*problem, bounds, parameters, rest, budget),
            None => self.solver.advance(&*problem, parameters, rest, budget),
        };

        let progress = match outcome {
            Ok(progress) => progress,
            Err(error) => {
                self.reset();
                return Err(error);
            }
        };

        if progress.is_finished() {
            problem.write_parameters(parameters);
            self.started = false;
            self.solver.reset_keeping_stats();
        }

        Ok(progress)
    }
}
