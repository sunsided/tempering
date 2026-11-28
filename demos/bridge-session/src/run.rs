//! [`Run`]: the bridge session as a [`tempering::live::Session`].

use tempering::live::{Session, Telemetry};
use tempering_core::{Budget, Error, Progress, StopReason, Work};
use truss_bridge::analysis::{Response, Solver};
use truss_bridge::layout::{DOFS, MEMBERS};
use truss_bridge::{Settings, Terms};

use crate::Drawing;

/// One annealing run of the truss bridge, with what a live display needs on top.
pub struct Run {
    /// The example's own session: bridge, annealer, moves and generator.
    session: truss_bridge::Session,
    /// The parameters the run was created with.
    settings: Settings,
    /// Solver for re-analyzing the best design; never used by the run itself.
    solver: Solver,
    /// Analysis of the best design found so far.
    best_response: Response,
    /// Cumulative counters, summed from the frames.
    totals: Totals,
    /// What the last frame did; `None` before the first frame.
    last: Option<truss_bridge::Frame>,
    /// The last error of the example, kept because [`Session`] reports only the core error.
    failure: Option<truss_bridge::Error>,
}

/// Counters summed over all frames of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Totals {
    /// Accepted proposals.
    accepted: u64,
    /// Rejected proposals.
    rejected: u64,
    /// Stiffness solves, including trials that were rolled back.
    solves: u64,
    /// Conjugate gradient iterations of those solves.
    iterations: u64,
}

impl Run {
    /// Starts a run from the full ground structure.
    ///
    /// # Errors
    ///
    /// Returns what [`truss_bridge::Session::new`] reports for invalid settings, or a
    /// failure to analyze the start design.
    pub fn new(settings: Settings) -> Result<Self, truss_bridge::Error> {
        let session = truss_bridge::Session::new(&settings)?;
        let mut solver = Solver::new()?;
        let mut best_response = empty_response();
        solver.solve(session.best_design(), &mut best_response)?;

        Ok(Self {
            session,
            settings,
            solver,
            best_response,
            totals: Totals::default(),
            last: None,
            failure: None,
        })
    }

    /// Returns the parameters of the run.
    #[must_use]
    pub const fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Returns the share of the run done, from zero to one.
    #[must_use]
    pub fn progress(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a progress bar does not need more than 53 bits"
        )]
        let share = self.session.state().step as f64 / self.settings.steps.max(1) as f64;

        share.min(1.0)
    }

    /// Returns what the last frame did, with its FEM solves and iterations.
    #[must_use]
    pub const fn last_frame(&self) -> Option<&truss_bridge::Frame> {
        self.last.as_ref()
    }

    /// Returns the error the example reported, if a frame failed.
    #[must_use]
    pub const fn failure(&self) -> Option<truss_bridge::Error> {
        self.failure
    }

    /// Returns the current design, drawn with its stresses and deformed shape.
    #[must_use]
    pub fn current(&self) -> Drawing {
        let bridge = self.session.bridge();

        Drawing::of(bridge.design(), bridge.response())
    }

    /// Returns the best design found so far, drawn with its stresses and deformed shape.
    #[must_use]
    pub fn best(&self) -> Drawing {
        Drawing::of(self.session.best_design(), &self.best_response)
    }

    /// Returns the objective terms of the current design and the FEM effort so far.
    #[must_use]
    pub fn figures(&self) -> Figures {
        let bridge = self.session.bridge();

        Figures {
            terms: *bridge.terms(),
            peak_displacement: bridge.response().peak_displacement(),
            members: bridge.design().member_count(),
            fem_solves: self.totals.solves,
            fem_iterations: self.totals.iterations,
        }
    }

    /// Runs one frame of the example's session and folds it into the counters.
    fn frame(&mut self, budget: &mut Budget) -> Result<truss_bridge::Frame, truss_bridge::Error> {
        let frame = self.session.frame(budget)?;

        self.totals.accepted += frame.accepted;
        self.totals.rejected += frame.rejected;
        self.totals.solves += frame.fem_solves;
        self.totals.iterations += frame.fem_iterations;

        if frame.new_bests > 0 {
            self.solver
                .solve(self.session.best_design(), &mut self.best_response)?;
        }

        Ok(frame)
    }
}

impl Session for Run {
    /// Advances the run; an error of the example is kept in [`Run::failure`] and reported
    /// as the core error it wraps, or as [`Error::InvalidParameter`] for a failed solve.
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        let frame = self.frame(budget).map_err(|error| {
            self.failure = Some(error);
            core_error(error)
        })?;

        self.last = Some(frame);

        Ok(progress(&frame))
    }

    fn telemetry(&self) -> Telemetry {
        let state = self.session.state();
        let temperature = self
            .last
            .map_or(self.settings.initial_temperature, |frame| frame.temperature);

        Telemetry {
            step: state.step,
            energy: state.energy,
            best_energy: state.best_energy,
            temperature: Some(temperature),
            accepted: self.totals.accepted,
            rejected: self.totals.rejected,
            solver_iterations: self.totals.iterations,
            complete: self.session.is_finished(),
        }
    }
}

/// The figures of the current design beyond the generic telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Figures {
    /// Objective terms of the current design: mass, compliance, overstress, defects.
    pub terms: Terms,
    /// Largest joint displacement of the current design, in meters.
    pub peak_displacement: f64,
    /// Number of members present in the current design.
    pub members: usize,
    /// Stiffness solves of the whole run, including rolled-back trials.
    pub fem_solves: u64,
    /// Conjugate gradient iterations of those solves.
    pub fem_iterations: u64,
}

/// Returns the progress of a frame in the core types.
fn progress(frame: &truss_bridge::Frame) -> Progress {
    let decided = frame.accepted + frame.rejected;
    let steps = u32::try_from(decided).unwrap_or(u32::MAX);
    let evaluations = u32::try_from(frame.fem_solves).unwrap_or(u32::MAX);
    let stop = if frame.finished {
        StopReason::Completed
    } else {
        StopReason::BudgetExhausted
    };

    Progress::new(Work::new(steps, evaluations, frame.work_units), stop)
}

/// Maps an error of the example to the core error a [`Session`] reports.
fn core_error(error: truss_bridge::Error) -> Error {
    match error {
        truss_bridge::Error::Anneal(inner) => inner,
        truss_bridge::Error::Fem(_)
        | truss_bridge::Error::NotConverged
        | truss_bridge::Error::Refine(_) => Error::InvalidParameter,
    }
}

/// Returns a response of zeros, to be overwritten by a solve.
const fn empty_response() -> Response {
    Response {
        displacement: [0.0; DOFS],
        stress: [0.0; MEMBERS],
        compliance: 0.0,
        iterations: 0,
        applications: 0,
    }
}
