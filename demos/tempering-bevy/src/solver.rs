//! The [`Solver`] component and the [`Paused`] marker.

use bevy_ecs::component::Component;
use tempering::live::Session;

use crate::{SolverBudget, SolverStatus};

/// A solver run, advanced once per frame by [`advance_solvers`](crate::advance_solvers).
///
/// The session is public, so that systems can read the solver state to draw it, or change
/// it (for example after the player edited the level; an annealing session then needs a
/// resync). [`SolverBudget`] and [`SolverStatus`] are inserted with their defaults if the
/// entity does not have them.
#[derive(Component, Debug, Default)]
#[require(SolverBudget, SolverStatus)]
pub struct Solver<S: Session + Send + Sync + 'static>(pub S);

/// Marks a solver that is not advanced until the marker is removed.
///
/// Pausing does not change where the run goes, only when: tempering and femto solvers do not depend on
/// how their work is spread over frames.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Paused;
