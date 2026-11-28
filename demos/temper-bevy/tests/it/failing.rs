//! A session that fails on its third frame.

use temper_san::live::{Budget, Error, Progress, Session, StopReason, Telemetry, Work};

/// Spends one step per frame and reports a non-finite energy on the third.
#[derive(Debug, Default)]
pub struct Failing {
    /// Frames advanced so far, including the failing one.
    pub calls: u64,
}

impl Session for Failing {
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        self.calls += 1;

        if self.calls == 3 {
            return Err(Error::NonFiniteEnergy);
        }

        let step = Work::new(1, 1, 1);
        budget.charge(step)?;

        Ok(Progress::new(step, StopReason::BudgetExhausted))
    }

    fn telemetry(&self) -> Telemetry {
        Telemetry {
            step: self.calls,
            ..Telemetry::default()
        }
    }
}
