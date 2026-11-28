//! [`Demo`]: the bridge run, its pacing and the figures of the last frame.

use bridge_session::{Run, Settings};
use temper_san::live::{Error, Frame, Pacer, PacerSettings, Session, Telemetry, run_frame};

/// One bridge run with a paced work-unit budget per frame.
pub struct Demo {
    /// The annealing run.
    run: Run,
    /// The budget of the next frame.
    pacer: Pacer,
    /// What the last frame did; `None` before the first frame.
    last_frame: Option<Frame>,
    /// Time the last frame's solver work took, in seconds, as reported by the page.
    last_seconds: f64,
    /// The run's figures after the last frame.
    telemetry: Telemetry,
}

impl Demo {
    /// Creates the run of `steps` proposals with `seed`, aiming at `target_seconds` of
    /// solver time per frame.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `steps` is zero, `target_seconds` is not
    /// positive and finite, or the start design cannot be analyzed.
    pub fn new(seed: u64, steps: u64, target_seconds: f64) -> Result<Self, Error> {
        let settings = Settings {
            seed,
            steps,
            ..Settings::default()
        };
        let run = Run::new(settings).map_err(|_| Error::InvalidParameter)?;
        let pacer = Pacer::new(PacerSettings {
            target_seconds,
            initial_work_units: 2_000,
            ..PacerSettings::default()
        })?;
        let telemetry = run.telemetry();

        Ok(Self {
            run,
            pacer,
            last_frame: None,
            last_seconds: 0.0,
            telemetry,
        })
    }

    /// Spends one frame's budget on the run.
    ///
    /// Call [`record_time`](Self::record_time) with the time this call took afterwards.
    ///
    /// # Errors
    ///
    /// Whatever the run reports; see [`Run::failure`] for the example's own error.
    pub fn advance(&mut self) -> Result<(), Error> {
        let frame = run_frame(&mut self.run, self.pacer.budget())?;

        self.last_frame = Some(frame);
        self.telemetry = self.run.telemetry();

        Ok(())
    }

    /// Records that the last [`advance`](Self::advance) took `seconds`.
    pub fn record_time(&mut self, seconds: f64) {
        self.last_seconds = seconds;

        if let Some(frame) = &self.last_frame {
            self.pacer.record(frame, seconds);
        }
    }

    /// Changes the solver time per frame.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `seconds` is not positive and finite.
    pub fn set_target_seconds(&mut self, seconds: f64) -> Result<(), Error> {
        self.pacer.set_target_seconds(seconds)
    }

    /// Returns the run.
    #[must_use]
    pub const fn run(&self) -> &Run {
        &self.run
    }

    /// Returns the pacer.
    #[must_use]
    pub const fn pacer(&self) -> &Pacer {
        &self.pacer
    }

    /// Returns the run's figures after the last frame.
    #[must_use]
    pub const fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    /// Returns what the last frame did; `None` before the first frame.
    #[must_use]
    pub const fn last_frame(&self) -> Option<&Frame> {
        self.last_frame.as_ref()
    }

    /// Returns the time the last frame took, in seconds.
    #[must_use]
    pub const fn last_seconds(&self) -> f64 {
        self.last_seconds
    }
}
