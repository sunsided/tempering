//! Messages written when a solver stops for good.

use bevy_ecs::entity::Entity;
use bevy_ecs::message::Message;
use temper_san::live::{Error, Telemetry};

/// Written once, in the frame a solver's run completes.
#[derive(Message, Debug, Clone, Copy, PartialEq)]
pub struct SolverFinished {
    /// The entity holding the [`Solver`](crate::Solver).
    pub entity: Entity,
    /// The run's final figures.
    pub telemetry: Telemetry,
}

/// Written once, in the frame a solver reports an error.
#[derive(Message, Debug, Clone, Copy, PartialEq)]
pub struct SolverFailed {
    /// The entity holding the [`Solver`](crate::Solver).
    pub entity: Entity,
    /// The error the session reported.
    pub error: Error,
}
