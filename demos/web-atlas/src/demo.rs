//! [`Demo`]: the run, its pacing and the figures of the last frame.

use atlas_session::{Layout, Run, Summary};
use temper_san::live::{Error, Frame, Pacer, PacerSettings, Session, Telemetry, run_frame};

/// Number of `u32` values per rectangle in [`Demo::rects`]: x, y, width, height, flags.
pub const RECT_FIELDS: usize = 5;

/// Flag bit of a rectangle that overlaps another one.
pub const RECT_OVERLAPPING: u32 = 1;

/// Flag bit of a rectangle that reaches past the atlas edge.
pub const RECT_OVERFLOWING: u32 = 2;

/// Flag bit of a rectangle that is turned by 90 degrees.
pub const RECT_ROTATED: u32 = 4;

/// One annealing run with a paced budget per frame.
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
    /// Creates the run of `steps` proposals for the instance of `seed`, aiming at
    /// `target_seconds` of solver time per frame.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `steps` is zero or `target_seconds` is not
    /// positive and finite.
    pub fn new(seed: u64, steps: u64, target_seconds: f64) -> Result<Self, Error> {
        let run = Run::new(seed, steps)?;
        let pacer = Pacer::new(PacerSettings {
            target_seconds,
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
    /// Call [`record_time`](Self::record_time) with the time this call took afterwards, so
    /// that the next budget follows the target.
    ///
    /// # Errors
    ///
    /// Whatever the annealer reports; the atlas energies are integers, so this does not
    /// happen in practice.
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

    /// Returns the packing figures of the current layout.
    #[must_use]
    pub fn summary(&self) -> Summary {
        self.run.summary()
    }

    /// Writes the current or best layout as [`RECT_FIELDS`] values per rectangle into `out`.
    ///
    /// The values are x, y, width, height in atlas pixels and the flags
    /// [`RECT_OVERLAPPING`], [`RECT_OVERFLOWING`] and [`RECT_ROTATED`].
    pub fn rects(&self, best: bool, out: &mut Vec<u32>) {
        let layout = if best {
            self.run.best()
        } else {
            self.run.current()
        };

        flatten(&layout, out);
    }
}

/// Writes a layout as flat `u32` records into `out`, replacing its contents.
fn flatten(layout: &Layout, out: &mut Vec<u32>) {
    out.clear();

    for rect in &layout.rects {
        let flags = flag(rect.overlapping, RECT_OVERLAPPING)
            | flag(rect.overflowing, RECT_OVERFLOWING)
            | flag(rect.rotated, RECT_ROTATED);

        out.extend_from_slice(&[rect.x, rect.y, rect.width, rect.height, flags]);
    }
}

/// Returns `bit` if `set`, otherwise zero.
const fn flag(set: bool, bit: u32) -> u32 {
    if set { bit } else { 0 }
}
