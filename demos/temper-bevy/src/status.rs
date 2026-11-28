//! The [`SolverStatus`] component.

use bevy_ecs::component::Component;
use temper_san::live::{Error, Frame, Telemetry, Work};

/// What a [`Solver`](crate::Solver) did so far; the source of a HUD.
///
/// Updated by [`advance_solvers`](crate::advance_solvers) after every frame the solver was
/// advanced in. Until the first frame, everything is zero.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
pub struct SolverStatus {
    /// The session's figures after the last frame.
    pub telemetry: Telemetry,
    /// What the last frame did; `None` before the first frame.
    pub last_frame: Option<Frame>,
    /// Wall-clock time the last frame's solver work took, in seconds.
    pub last_seconds: f64,
    /// Number of frames the solver was advanced in, including frames that did nothing.
    pub frames: u64,
    /// Work spent over all frames.
    pub spent: Work,
    /// The error the session reported, if any. A failed solver is not advanced again.
    pub error: Option<Error>,
}

impl SolverStatus {
    /// Returns `true` once the solver completed or failed and will not be advanced again.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.telemetry.complete || self.error.is_some()
    }
}
