//! The report a budgeted solver call hands back to its caller.

use crate::Work;

/// Why a budgeted solver call returned.
///
/// The enum is `#[non_exhaustive]`: solvers added later may introduce further reasons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum StopReason {
    /// The next unit of work did not fit into the budget. Call again with a fresh budget to
    /// continue exactly where the solver stopped.
    BudgetExhausted,
    /// The solver reached the end of its configured run, such as a total step limit.
    Completed,
    /// The solver met its convergence criterion, such as a residual tolerance.
    Converged,
}

impl StopReason {
    /// Returns `true` if calling the solver again can make further progress.
    #[must_use]
    pub const fn is_resumable(self) -> bool {
        matches!(self, Self::BudgetExhausted)
    }
}

/// What one budgeted solver call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Progress {
    /// Work performed during this call only, not since the solver was created.
    pub spent: Work,
    /// Why the call returned.
    pub stop: StopReason,
}

impl Progress {
    /// Creates a progress report.
    #[must_use]
    pub const fn new(spent: Work, stop: StopReason) -> Self {
        Self { spent, stop }
    }

    /// Returns `true` if the solver has nothing left to do.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        !self.stop.is_resumable()
    }
}

#[cfg(test)]
mod tests {
    use super::{Progress, StopReason};
    use crate::Work;

    /// Only a budget stop leaves work for a later call.
    #[test]
    fn only_budget_exhaustion_is_resumable() {
        assert!(StopReason::BudgetExhausted.is_resumable());
        assert!(!StopReason::Completed.is_resumable());
        assert!(!StopReason::Converged.is_resumable());
    }

    /// `is_finished` is the negation of resumability.
    #[test]
    fn finished_mirrors_stop_reason() {
        let paused = Progress::new(Work::ZERO, StopReason::BudgetExhausted);
        let done = Progress::new(Work::ZERO, StopReason::Completed);

        assert!(!paused.is_finished());
        assert!(done.is_finished());
    }
}
