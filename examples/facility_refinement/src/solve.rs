//! The driver: anneal, restore the best layout, refine the depot positions.

use core::fmt;

use rand_core::Rng;
use tempering::{Annealer, Checkpoint, Geometric, ReversibleProblem, Symmetric};
use tempering_core::gradient::{Bounds, Differentiable, LbfgsConfig, Refinement};
use tempering_core::{Budget, StopReason};

use crate::moves::Moves;
use crate::{DEPOTS, Layout, MAP, Placement};

/// Workspace entries the refinement needs: the eight depot coordinates plus L-BFGS with
/// eight curvature pairs, `(4 + 2 * 8) * 8 + 2 * 8`.
pub const WORKSPACE: usize = 2 * DEPOTS + (4 + 2 * 8) * 2 * DEPOTS + 2 * 8;

/// The parameters of a hybrid run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Proposals of the annealing phase.
    pub steps: u64,
    /// Temperature of the first proposal, in delivery-kilometres.
    pub initial_temperature: f64,
    /// Temperature of the last proposal.
    pub final_temperature: f64,
    /// Evaluations of cost and gradient the refinement may spend.
    pub evaluations: u32,
    /// The refinement stops when no depot coordinate has a projected gradient above this,
    /// in deliveries per week.
    pub tolerance: f64,
    /// Maximum number of times the refined depots get their customers reassigned to the
    /// nearest depot and are refined again. Zero refines once.
    pub rounds: u32,
}

impl Default for Settings {
    /// 40 000 proposals from 50 down to 0.05, then up to 200 gradient evaluations per
    /// refinement with a tolerance of `1e-8`, and up to 10 reassignment rounds.
    fn default() -> Self {
        Self {
            steps: 40_000,
            initial_temperature: 50.0,
            final_temperature: 0.05,
            evaluations: 200,
            tolerance: 1e-8,
            rounds: 10,
        }
    }
}

/// What a hybrid run achieved. Costs are in delivery-kilometres per week.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Cost of the starting layout.
    pub initial: f64,
    /// Cost of the best layout annealing found.
    pub annealed: f64,
    /// Cost after refining the depot positions of that layout.
    pub refined: f64,
    /// Largest projected gradient entry after refinement.
    pub gradient: f64,
    /// Accepted L-BFGS steps, summed over all refinements.
    pub iterations: u32,
    /// Evaluations of cost and gradient, summed over all refinements.
    pub evaluations: u32,
    /// Customers that changed depot in the reassignment rounds.
    pub reassigned: usize,
    /// Why the refinement stopped.
    pub stop: StopReason,
}

/// Why a run failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// The annealer rejected its settings or met a non-finite cost.
    Annealing(tempering_core::Error),
    /// The refinement failed.
    Refinement(tempering_core::gradient::Error),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Annealing(inner) => write!(f, "annealing failed: {inner}"),
            Self::Refinement(inner) => write!(f, "refinement failed: {inner}"),
        }
    }
}

impl core::error::Error for Failure {}

/// Anneals `placement` for [`Settings::steps`] proposals, then refines the depot positions
/// of the best layout found, and leaves `placement` in the refined layout.
///
/// After each refinement every customer is moved to its nearest depot; if any moved, the
/// positions are refined again, up to [`Settings::rounds`] times. Annealing leaves a few
/// customers with a depot that is not their nearest, because at a low temperature the
/// reassignment that would fix it and the shift that would justify it are proposed
/// separately.
///
/// # Errors
///
/// Returns [`Failure::Annealing`] if the temperatures or the step count do not describe a
/// valid geometric schedule, and [`Failure::Refinement`] if L-BFGS fails, which for this
/// smooth convex refinement problem does not happen.
pub fn run<R: Rng + ?Sized>(
    placement: &mut Placement,
    rng: &mut R,
    settings: &Settings,
) -> Result<Outcome, Failure> {
    let initial = ReversibleProblem::energy(placement);
    let annealed = anneal(placement, rng, settings).map_err(Failure::Annealing)?;
    let mut outcome = refine(placement, settings).map_err(Failure::Refinement)?;

    for _ in 0..settings.rounds {
        let moved = placement.assign_nearest();

        if moved == 0 {
            break;
        }

        let round = refine(placement, settings).map_err(Failure::Refinement)?;

        outcome = Outcome {
            iterations: outcome.iterations + round.iterations,
            evaluations: outcome.evaluations + round.evaluations,
            reassigned: outcome.reassigned + moved,
            ..round
        };
    }

    Ok(Outcome {
        initial,
        annealed,
        ..outcome
    })
}

/// Anneals `placement` and leaves it in the best layout found, whose cost is returned.
///
/// # Errors
///
/// Returns [`tempering_core::Error::InvalidParameter`] for an invalid schedule.
pub fn anneal<R: Rng + ?Sized>(
    placement: &mut Placement,
    rng: &mut R,
    settings: &Settings,
) -> Result<f64, tempering_core::Error> {
    let schedule = Geometric::between(
        settings.initial_temperature,
        settings.final_temperature,
        settings.steps,
    )?;
    let mut annealer: Annealer<Placement, Geometric<f64>, Checkpoint<Layout>> =
        Annealer::with_checkpoint(schedule, placement, *placement.layout())?
            .with_step_limit(settings.steps);

    annealer.advance(
        placement,
        &mut Symmetric(Moves),
        rng,
        &mut Budget::Steps(u32::MAX),
    )?;
    annealer.restore_best(placement);

    Ok(ReversibleProblem::energy(placement))
}

/// Refines the depot positions of `placement` inside the map with the assignment frozen.
///
/// The returned outcome has the refinement fields set; `initial` and `annealed` hold the
/// cost before refinement.
///
/// # Errors
///
/// Any error of [`Refinement::advance_bounded`].
pub fn refine(
    placement: &mut Placement,
    settings: &Settings,
) -> Result<Outcome, tempering_core::gradient::Error> {
    let before = ReversibleProblem::energy(placement);
    let lower = [0.0; 2 * DEPOTS];
    let upper = [MAP; 2 * DEPOTS];
    let bounds = Bounds::new(&lower, &upper)?;
    let mut refinement = Refinement::new(LbfgsConfig::new(settings.tolerance))?;
    let mut workspace = [0.0; WORKSPACE];
    debug_assert_eq!(refinement.workspace_len(placement), WORKSPACE);

    let progress = refinement.advance_bounded(
        placement,
        &bounds,
        &mut workspace,
        &mut Budget::Evaluations(settings.evaluations),
    )?;

    if !progress.is_finished() {
        refinement.write_current(placement, &mut workspace)?;
    }

    let stats = *refinement.stats();

    Ok(Outcome {
        initial: before,
        annealed: before,
        refined: placement.value(&parameters(placement), &mut []),
        gradient: stats.gradient,
        iterations: stats.iterations,
        evaluations: stats.evaluations,
        reassigned: 0,
        stop: progress.stop,
    })
}

/// The depot positions of `placement` as a flat vector.
fn parameters(placement: &Placement) -> [f64; 2 * DEPOTS] {
    let mut x = [0.0; 2 * DEPOTS];
    tempering_core::gradient::Parameterized::read_parameters(placement, &mut x);

    x
}
