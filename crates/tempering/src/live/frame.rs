//! [`Frame`]: what one budgeted call of a session did.

use tempering_core::{Budget, Error, Progress, StopReason, Work};

use crate::live::{Session, Telemetry};

/// The outcome of one frame: the work spent and the change of the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Work charged to the frame's budget.
    pub spent: Work,
    /// Why the frame ended.
    pub stop: StopReason,
    /// Proposals accepted during the frame.
    pub accepted: u64,
    /// Proposals rejected during the frame.
    pub rejected: u64,
    /// Inner solver iterations run during the frame.
    pub solver_iterations: u64,
}

impl Frame {
    /// Builds the frame report from the telemetry before and after a call and its progress.
    ///
    /// Counters are cumulative, so the frame's share is their difference. A counter that went
    /// down (the session was restarted between the readings) counts as zero.
    #[must_use]
    pub const fn between(before: &Telemetry, after: &Telemetry, progress: Progress) -> Self {
        Self {
            spent: progress.spent,
            stop: progress.stop,
            accepted: after.accepted.saturating_sub(before.accepted),
            rejected: after.rejected.saturating_sub(before.rejected),
            solver_iterations: after
                .solver_iterations
                .saturating_sub(before.solver_iterations),
        }
    }

    /// Returns the share of the frame's decided proposals that were accepted, or `None` if
    /// none was decided.
    #[must_use]
    pub fn acceptance_rate(&self) -> Option<f64> {
        let decided = self.accepted.saturating_add(self.rejected);

        if decided == 0 {
            return None;
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "a rate for display does not need more than 53 bits"
        )]
        let rate = self.accepted as f64 / decided as f64;

        Some(rate)
    }
}

/// Advances `session` by one frame of `budget` and reports what the frame did.
///
/// # Errors
///
/// Whatever [`Session::advance`] reports.
pub fn run_frame<S: Session + ?Sized>(session: &mut S, budget: Budget) -> Result<Frame, Error> {
    let before = session.telemetry();
    let mut budget = budget;
    let progress = session.advance(&mut budget)?;
    let after = session.telemetry();

    Ok(Frame::between(&before, &after, progress))
}
