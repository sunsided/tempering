//! [`Pacer`]: a work-unit budget per frame that follows a target frame time.

use tempering_core::{Budget, Error, StopReason};

use crate::live::Frame;

/// Parameters of a [`Pacer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PacerSettings {
    /// Time a frame's solver work should take, in seconds. Positive and finite.
    pub target_seconds: f64,
    /// Budget of the first frame, before any throughput was measured.
    pub initial_work_units: u64,
    /// Smallest budget handed out, at least one, so that a run always makes progress.
    pub min_work_units: u64,
    /// Largest budget handed out, at least [`min_work_units`](Self::min_work_units). Caps
    /// the damage of one badly measured frame.
    pub max_work_units: u64,
    /// Weight of the newest throughput sample in the running estimate, in `(0, 1]`. One
    /// follows every frame exactly; smaller values smooth out timer jitter.
    pub smoothing: f64,
}

impl Default for PacerSettings {
    /// Four milliseconds per frame, a quarter of a 60 Hz frame, starting at 1024 work units.
    fn default() -> Self {
        Self {
            target_seconds: 0.004,
            initial_work_units: 1024,
            min_work_units: 1,
            max_work_units: 1 << 24,
            smoothing: 0.25,
        }
    }
}

/// Picks the work-unit budget of each frame from the throughput measured so far.
///
/// The pacer keeps an exponentially smoothed estimate of work units per second and hands out
/// `estimate × target time`, clamped to the configured range. It never reads a clock: the
/// caller measures how long the solver part of a frame took (`performance.now()` in a
/// browser, `Instant` on a desktop or in Bevy) and passes it to [`record`](Self::record). The same sequence of measurements therefore gives the same
/// budgets on every platform, which keeps tests deterministic.
///
/// Since tempering and femto solvers do not depend on how their work is sliced, pacing changes how fast a
/// run progresses, never where it goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pacer {
    /// The validated parameters.
    settings: PacerSettings,
    /// Smoothed throughput in work units per second; `None` until the first usable sample.
    rate: Option<f64>,
    /// Budget of the next frame in work units, within the configured range.
    next: u64,
}

impl Pacer {
    /// Creates a pacer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if the target time is not positive and finite, the
    /// smoothing is outside `(0, 1]`, the minimum is zero or the maximum is below the minimum.
    pub fn new(settings: PacerSettings) -> Result<Self, Error> {
        let valid = settings.target_seconds.is_finite()
            && settings.target_seconds > 0.0
            && settings.smoothing > 0.0
            && settings.smoothing <= 1.0
            && settings.min_work_units >= 1
            && settings.max_work_units >= settings.min_work_units;

        if !valid {
            return Err(Error::InvalidParameter);
        }

        let next = settings
            .initial_work_units
            .clamp(settings.min_work_units, settings.max_work_units);

        Ok(Self {
            settings,
            rate: None,
            next,
        })
    }

    /// Returns the parameters.
    #[must_use]
    pub const fn settings(&self) -> &PacerSettings {
        &self.settings
    }

    /// Returns the budget for the next frame.
    #[must_use]
    pub const fn budget(&self) -> Budget {
        Budget::WorkUnits(self.next)
    }

    /// Returns the budget for the next frame in work units.
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        self.next
    }

    /// Returns the smoothed throughput in work units per second, once one was measured.
    #[must_use]
    pub const fn throughput(&self) -> Option<f64> {
        self.rate
    }

    /// Records that `frame` took `seconds` and updates the next budget.
    ///
    /// A frame that ran out of budget without spending anything was starved: its budget
    /// cannot cover a single proposal, whose work is known only once it is evaluated. The
    /// budget is then doubled (up to the maximum), so a run never stalls below the cost of
    /// its most expensive move. Otherwise the frame is a throughput sample, see
    /// [`record_sample`](Self::record_sample).
    pub fn record(&mut self, frame: &Frame, seconds: f64) {
        let starved = frame.spent.work_units == 0 && frame.stop == StopReason::BudgetExhausted;

        if starved {
            self.next = self
                .next
                .saturating_mul(2)
                .min(self.settings.max_work_units);
            return;
        }

        self.record_sample(frame.spent.work_units, seconds);
    }

    /// Records that `work_units` were spent in `seconds` and updates the next budget.
    ///
    /// Samples without work or with a time that is not positive and finite carry no
    /// information about throughput and are ignored. That covers a finished run, which
    /// spends nothing, and a coarse timer that reports zero for a short frame.
    pub fn record_sample(&mut self, work_units: u64, seconds: f64) {
        if work_units == 0 || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "a throughput estimate does not need more than 53 bits"
        )]
        let sample = work_units as f64 / seconds;

        let rate = match self.rate {
            None => sample,
            Some(rate) => rate + self.settings.smoothing * (sample - rate),
        };

        self.rate = Some(rate);
        self.next = self.clamped(rate * self.settings.target_seconds);
    }

    /// Changes the target frame time and recomputes the next budget from the estimate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `seconds` is not positive and finite. The pacer
    /// is unchanged in that case.
    pub fn set_target_seconds(&mut self, seconds: f64) -> Result<(), Error> {
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(Error::InvalidParameter);
        }

        self.settings.target_seconds = seconds;

        if let Some(rate) = self.rate {
            self.next = self.clamped(rate * seconds);
        }

        Ok(())
    }

    /// Rounds a budget estimate down to whole work units within the configured range.
    fn clamped(&self, estimate: f64) -> u64 {
        let min = self.settings.min_work_units;
        let max = self.settings.max_work_units;

        #[expect(
            clippy::cast_precision_loss,
            reason = "the bounds only need to be compared approximately"
        )]
        let (low, high) = (min as f64, max as f64);

        if estimate.is_nan() || estimate <= low {
            return min;
        }

        if estimate >= high {
            return max;
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the estimate lies strictly between two u64 bounds here"
        )]
        let units = estimate as u64;

        units.clamp(min, max)
    }
}
