//! The [`Session`] trait and the [`Telemetry`] it reports.

use tempering_core::{Budget, Error, Progress};

/// A solver run that can be advanced frame by frame.
///
/// Implementations own everything the run needs between frames (state, schedule, random
/// number generator), so a frame is one call with a budget and nothing else. The budget is
/// decremented in place and never overdrawn, the contract of every tempering and femto solver.
pub trait Session {
    /// Advances the run until `budget` is exhausted or the run is complete.
    ///
    /// # Errors
    ///
    /// Whatever the underlying solver reports. After an error the session must still report
    /// consistent [`Telemetry`]; whether it can continue is up to the solver.
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error>;

    /// Returns the current figures of the run.
    ///
    /// Called before and after every frame by [`run_frame`](crate::live::run_frame), so it should
    /// be cheap: read counters, do not evaluate the objective.
    fn telemetry(&self) -> Telemetry;
}

impl<S: Session + ?Sized> Session for &mut S {
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        (**self).advance(budget)
    }

    fn telemetry(&self) -> Telemetry {
        (**self).telemetry()
    }
}

/// The figures of a run that a HUD shows.
///
/// All values are cumulative since the run started. Energies and temperatures are
/// converted to `f64` for display, see [`Reading`](crate::live::Reading); they are not meant to be
/// fed back into a solver.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Telemetry {
    /// Number of outer iterations so far: proposals for an annealer, time steps or Newton
    /// iterations for a FEM solver.
    pub step: u64,
    /// Objective value of the current state.
    pub energy: f64,
    /// Lowest objective value seen so far.
    pub best_energy: f64,
    /// Temperature the next proposal is decided at; `None` for solvers without one.
    pub temperature: Option<f64>,
    /// Number of accepted proposals; zero for solvers that do not propose.
    pub accepted: u64,
    /// Number of rejected proposals; zero for solvers that do not propose.
    pub rejected: u64,
    /// Number of inner linear or nonlinear solver iterations, for example conjugate
    /// gradient iterations of the FEM solves an objective ran. Zero if there are none.
    pub solver_iterations: u64,
    /// `true` once the run reached its end and further frames do nothing.
    pub complete: bool,
}

impl Telemetry {
    /// Returns the number of decided proposals, accepted plus rejected.
    #[must_use]
    pub const fn proposals(&self) -> u64 {
        self.accepted.saturating_add(self.rejected)
    }
}
