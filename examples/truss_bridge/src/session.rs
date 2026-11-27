//! The driver: an annealing run cut into frames, with the numbers a display needs.

use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    AnnealState, Annealer, Budget, Checkpoint, Geometric, Observer, StopReason, Symmetric,
    Unobserved,
};

use crate::Error;
use crate::bridge::{Bridge, Effort};
use crate::design::Design;
use crate::moves::Redesign;
use crate::objective::{Terms, Weights};

/// The annealer type of the example: geometric cooling, best design kept in a checkpoint.
pub type BridgeAnnealer = Annealer<Bridge, Geometric<f64>, Checkpoint<Design>>;

/// The parameters of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Total number of proposals.
    pub steps: u64,
    /// Temperature of the first proposal, in kilograms like the energy.
    pub initial_temperature: f64,
    /// Temperature of the last proposal.
    pub final_temperature: f64,
    /// Seed of the random number generator. The run is a function of the settings.
    pub seed: u64,
    /// Weights of the objective.
    pub weights: Weights,
}

impl Default for Settings {
    /// 40 000 proposals, cooling from 200 kg to 0.5 kg, seed 2026.
    ///
    /// At 200 kg, adding back a heavy steel diagonal (about 90 kg) is accepted two times in
    /// three, so the early run restructures freely. At 0.5 kg only improvements and
    /// near-ties pass, which polishes sections and joint positions.
    fn default() -> Self {
        Self {
            steps: 40_000,
            initial_temperature: 200.0,
            final_temperature: 0.5,
            seed: 2026,
            weights: Weights::default(),
        }
    }
}

/// What one call of [`Session::frame`] did, and where the run stands after it.
///
/// This is the whole interface between the optimization and a display. It is plain data
/// with no reference to an engine: a game would copy it into a resource once per frame, a
/// web page would post it to the main thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// Proposals decided since the run began.
    pub step: u64,
    /// Energy of the current design, in kilograms.
    pub energy: f64,
    /// Lowest energy seen so far.
    pub best_energy: f64,
    /// Temperature the next proposal will be decided at.
    pub temperature: f64,
    /// Proposals accepted in this frame.
    pub accepted: u64,
    /// Proposals rejected in this frame.
    pub rejected: u64,
    /// New best designs found in this frame.
    pub new_bests: u64,
    /// Stiffness solves run in this frame, including trials that were rolled back.
    pub fem_solves: u64,
    /// Conjugate gradient iterations of those solves.
    pub fem_iterations: u64,
    /// Work units charged to the budget in this frame: stiffness operator applications of
    /// the proposals that were decided.
    pub work_units: u64,
    /// `true` once the run has processed all its proposals.
    pub finished: bool,
}

/// One annealing run over a [`Bridge`], advanced a frame at a time.
///
/// The session owns the problem, the annealer, the move generator and the random number
/// generator. It is where the two halves of the example meet: `temper-san` drives it,
/// `femto` scores it, and neither knows the other.
///
/// ```mermaid
/// flowchart LR
///     L[frame loop] -- Budget --> S[Session::frame]
///     S --> A[Annealer::advance_with]
///     A -- begin / commit / rollback --> B[Bridge]
///     B -- K u = f --> F[femto: Jacobi-PCG]
///     S -- Frame --> H[HUD]
///     B -- Design, Response --> V[structure and stress overlay]
/// ```
///
/// # Examples
///
/// ```
/// use temper_san::Budget;
/// use truss_bridge::{Session, Settings};
///
/// let settings = Settings { steps: 300, ..Settings::default() };
/// let mut session = Session::new(&settings)?;
///
/// while !session.is_finished() {
///     // At most 2 000 stiffness operator applications per frame.
///     let frame = session.frame(&mut Budget::WorkUnits(2_000))?;
///     assert!(frame.work_units <= 2_000);
/// }
///
/// let outcome = session.finish();
/// assert!(outcome.best_energy < outcome.initial_energy);
/// # Ok::<(), truss_bridge::Error>(())
/// ```
pub struct Session {
    /// The problem, holding the current design and its analysis.
    bridge: Bridge,
    /// The annealing state machine with the best design in its checkpoint.
    annealer: BridgeAnnealer,
    /// The move generator.
    kernel: Symmetric<Redesign>,
    /// The source of all randomness of the run.
    rng: Xoshiro256PlusPlus,
    /// Objective terms of the design the run started from.
    initial: Terms,
    /// Energy of the design the run started from.
    initial_energy: f64,
}

/// What a finished run achieved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Objective terms of the design the run started from.
    pub initial: Terms,
    /// Energy of the design the run started from.
    pub initial_energy: f64,
    /// Objective terms of the best design found.
    pub best: Terms,
    /// Energy of the best design found.
    pub best_energy: f64,
    /// Proposal index right after which the best design was reached.
    pub best_step: u64,
    /// Finite element work of the whole run.
    pub effort: Effort,
}

impl Session {
    /// Starts a run from the full ground structure, see [`Design::ground_structure`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Anneal`] if the temperatures or the step count do not describe a
    /// cooling schedule. The ground structure itself always solves.
    pub fn new(settings: &Settings) -> Result<Self, Error> {
        Self::from_design(Design::ground_structure(), settings)
    }

    /// Starts a run from `design`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Anneal`] for invalid settings, and [`Error::NotConverged`] or
    /// [`Error::Fem`] if `design` cannot be solved.
    pub fn from_design(design: Design, settings: &Settings) -> Result<Self, Error> {
        let bridge = Bridge::new(design, settings.weights)?;
        let schedule = Geometric::between(
            settings.initial_temperature,
            settings.final_temperature,
            settings.steps,
        )?;
        let annealer = Annealer::with_checkpoint(schedule, &bridge, design)?;

        Ok(Self {
            initial: *bridge.terms(),
            initial_energy: annealer.state().energy,
            bridge,
            annealer: annealer.with_step_limit(settings.steps),
            kernel: Symmetric(Redesign),
            rng: Xoshiro256PlusPlus::seed_from_u64(settings.seed),
        })
    }

    /// Runs as many proposals as `budget` allows and reports what happened.
    ///
    /// Any [`Budget`] works. `Budget::WorkUnits` limits the stiffness operator applications
    /// of the frame and is the one to use for a fixed time per frame; it must be at least
    /// the cost of one solve, a few dozen units, or the run cannot progress. The path of
    /// the run does not depend on how it is cut into frames.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Anneal`] if the annealer reports an error. With the finite energies
    /// and temperatures of this example that does not happen.
    pub fn frame(&mut self, budget: &mut Budget) -> Result<Frame, Error> {
        self.frame_with(budget, &mut Unobserved)
    }

    /// Like [`frame`](Self::frame), and hands the report of every decided proposal to
    /// `observer`, for a display that wants each accept and reject.
    ///
    /// # Errors
    ///
    /// Same as [`frame`](Self::frame).
    pub fn frame_with<O>(&mut self, budget: &mut Budget, observer: &mut O) -> Result<Frame, Error>
    where
        O: Observer<f64> + ?Sized,
    {
        let before = self.annealer.state().stats;
        let effort = *self.bridge.effort();

        let progress = self.annealer.advance_with(
            &mut self.bridge,
            &mut self.kernel,
            &mut self.rng,
            budget,
            observer,
        )?;

        let state = self.annealer.state();

        Ok(Frame {
            step: state.step,
            energy: state.energy,
            best_energy: state.best_energy,
            temperature: self.annealer.temperature(),
            accepted: state.stats.accepted - before.accepted,
            rejected: state.stats.rejected - before.rejected,
            new_bests: state.stats.new_bests - before.new_bests,
            fem_solves: self.bridge.effort().solves - effort.solves,
            fem_iterations: self.bridge.effort().iterations - effort.iterations,
            work_units: progress.spent.work_units,
            finished: progress.stop == StopReason::Completed,
        })
    }

    /// Returns `true` once the run has processed all its proposals.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.annealer.is_complete()
    }

    /// Returns the problem: the current design, its displacements, stresses and terms.
    #[must_use]
    pub const fn bridge(&self) -> &Bridge {
        &self.bridge
    }

    /// Returns the best design found so far.
    #[must_use]
    pub fn best_design(&self) -> &Design {
        self.annealer.best_snapshot()
    }

    /// Returns the counters and energies of the annealer.
    #[must_use]
    pub const fn state(&self) -> &AnnealState<f64> {
        self.annealer.state()
    }

    /// Puts the bridge into the best design found and reports what the run achieved.
    ///
    /// May be called before the run is finished, and the run can continue afterwards from
    /// the best design.
    pub fn finish(&mut self) -> Outcome {
        self.annealer.restore_best(&mut self.bridge);

        Outcome {
            initial: self.initial,
            initial_energy: self.initial_energy,
            best: *self.bridge.terms(),
            best_energy: temper_san::TransactionalProblem::energy(&self.bridge),
            best_step: self.annealer.state().best_step,
            effort: *self.bridge.effort(),
        }
    }
}
