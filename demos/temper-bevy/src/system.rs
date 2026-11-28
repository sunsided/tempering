//! [`advance_solvers`]: the system that spends each solver's frame budget.

use bevy_ecs::entity::Entity;
use bevy_ecs::message::MessageWriter;
use bevy_ecs::query::Without;
use bevy_ecs::system::Query;
use bevy_platform::time::Instant;
use temper_san::live::{Error, Frame, Session, run_frame};

use crate::{Paused, Solver, SolverBudget, SolverFailed, SolverFinished, SolverStatus};

/// The components the system reads and writes per solver.
type SolverItem<'a, S> = (
    Entity,
    &'a mut Solver<S>,
    &'a mut SolverBudget,
    &'a mut SolverStatus,
);

/// Advances every running, unpaused [`Solver<S>`] by its [`SolverBudget`].
///
/// Per solver and frame: run one budget, time it, feed the time to a pacer, update the
/// [`SolverStatus`], and write [`SolverFinished`] or [`SolverFailed`] when the run stops.
/// Solvers that are done are skipped.
pub fn advance_solvers<S: Session + Send + Sync + 'static>(
    mut solvers: Query<SolverItem<S>, Without<Paused>>,
    mut finished: MessageWriter<SolverFinished>,
    mut failed: MessageWriter<SolverFailed>,
) {
    for (entity, mut solver, mut budget, mut status) in &mut solvers {
        if status.is_done() {
            continue;
        }

        match timed_frame(&mut solver.0, &budget) {
            Ok((frame, seconds)) => {
                pace(&mut budget, &frame, seconds);
                record(&mut status, solver.0.telemetry(), frame, seconds);

                if status.telemetry.complete {
                    finished.write(SolverFinished {
                        entity,
                        telemetry: status.telemetry,
                    });
                }
            }
            Err(error) => {
                status.error = Some(error);
                status.telemetry = solver.0.telemetry();
                failed.write(SolverFailed { entity, error });
            }
        }
    }
}

/// Runs one frame of `session` and measures how long it took, in seconds.
fn timed_frame<S: Session>(session: &mut S, budget: &SolverBudget) -> Result<(Frame, f64), Error> {
    let started = Instant::now();
    let frame = run_frame(session, budget.next())?;

    Ok((frame, started.elapsed().as_secs_f64()))
}

/// Lets a paced budget learn from the frame; a fixed budget stays as it is.
fn pace(budget: &mut SolverBudget, frame: &Frame, seconds: f64) {
    if let SolverBudget::Paced(pacer) = budget {
        pacer.record(frame, seconds);
    }
}

/// Folds one frame into the status.
fn record(
    status: &mut SolverStatus,
    telemetry: temper_san::live::Telemetry,
    frame: Frame,
    seconds: f64,
) {
    status.telemetry = telemetry;
    status.last_frame = Some(frame);
    status.last_seconds = seconds;
    status.frames += 1;
    status.spent = status.spent.saturating_add(frame.spent);
}
