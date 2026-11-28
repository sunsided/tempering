//! [`Run`]: the annealing session of one atlas instance.

use rectangle_packing::{ATLAS, Atlas, Mover, Placement, RECTS, SplitMix64, Terms, cooling};
use tempering::live::{AnnealSession, Session, Telemetry};
use tempering::{Annealer, Checkpoint, Geometric, Metropolis, Symmetric};
use tempering_core::{Budget, Error, Progress};

use crate::Layout;

/// The session type: the example's atlas, cooling and moves, with the best layout kept.
type Inner = AnnealSession<
    Atlas,
    Geometric<f64>,
    Checkpoint<[Placement; RECTS]>,
    Metropolis,
    Symmetric<Mover>,
    SplitMix64,
>;

/// One annealing run of the atlas instance of a seed.
///
/// The instance (rectangle sizes and scattered start) and the random stream of the run both
/// come from the seed, so a seed and a proposal count reproduce a run exactly, however it is
/// cut into frames.
pub struct Run {
    /// The session the frames advance.
    session: Inner,
    /// Seed the instance and the run were created from.
    seed: u64,
    /// Total number of proposals of the run.
    steps: u64,
}

impl Run {
    /// Creates the run of `steps` proposals for the instance of `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `steps` is zero.
    pub fn new(seed: u64, steps: u64) -> Result<Self, Error> {
        if steps == 0 {
            return Err(Error::InvalidParameter);
        }

        let mut rng = SplitMix64::new(seed);
        let atlas = Atlas::scattered(&mut rng);
        let storage = [Placement::default(); RECTS];
        let annealer =
            Annealer::with_checkpoint(cooling(steps)?, &atlas, storage)?.with_step_limit(steps);

        Ok(Self {
            session: AnnealSession::new(annealer, atlas, Symmetric(Mover), rng),
            seed,
            steps,
        })
    }

    /// Returns the seed of the instance.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the total number of proposals of the run.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Returns the share of the run done, from zero to one.
    #[must_use]
    pub fn progress(&self) -> f64 {
        let step = self.session.annealer().state().step;

        #[expect(
            clippy::cast_precision_loss,
            reason = "a progress bar does not need more than 53 bits"
        )]
        let share = step as f64 / self.steps as f64;

        share.min(1.0)
    }

    /// Returns the atlas in its current state.
    #[must_use]
    pub const fn atlas(&self) -> &Atlas {
        self.session.problem()
    }

    /// Returns the current layout, ready to draw.
    #[must_use]
    pub fn current(&self) -> Layout {
        Layout::of(self.atlas(), self.atlas().placements())
    }

    /// Returns the best layout found so far, ready to draw.
    #[must_use]
    pub fn best(&self) -> Layout {
        Layout::of(self.atlas(), self.session.annealer().best_snapshot())
    }

    /// Returns the problem figures of the current layout.
    ///
    /// This is a full evaluation of the atlas (about two thousand terms), cheap enough
    /// once per frame and never needed by the run itself.
    #[must_use]
    pub fn summary(&self) -> Summary {
        Summary::of(self.atlas().terms(), self.atlas().total_area())
    }
}

impl Session for Run {
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        self.session.advance(budget)
    }

    fn telemetry(&self) -> Telemetry {
        self.session.telemetry()
    }
}

/// The problem-specific figures of a layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Square pixels covered by more than one rectangle, counted once per pair.
    pub overlap: u64,
    /// Square pixels of rectangles outside the atlas.
    pub overflow: u64,
    /// Area of the origin-anchored bounding box of all rectangles, in square pixels.
    pub bounding_area: u64,
    /// Total area of the rectangles divided by the bounding area; at most one for a valid
    /// layout.
    pub fill: f64,
    /// Bounding area divided by the atlas area.
    pub atlas_use: f64,
    /// `true` if nothing overlaps and nothing sticks out.
    pub valid: bool,
}

impl Summary {
    /// Derives the figures from the energy terms and the total rectangle area.
    fn of(terms: Terms, total_area: u64) -> Self {
        Self {
            overlap: terms.overlap,
            overflow: terms.overflow,
            bounding_area: terms.bounding_area,
            fill: ratio(total_area, terms.bounding_area),
            atlas_use: ratio(terms.bounding_area, u64::from(ATLAS) * u64::from(ATLAS)),
            valid: terms.is_valid(),
        }
    }
}

/// Returns `part / whole`, or zero for an empty whole.
fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        return 0.0;
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "areas of a 1024 x 1024 atlas are far below 2^53"
    )]
    let quotient = part as f64 / whole as f64;

    quotient
}
