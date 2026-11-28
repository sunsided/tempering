//! Owned particle storage that lends itself to the solver as `Particles`.

use alloc::vec;
use alloc::vec::Vec;

use femto_core::Scalar;
use femto_xpbd::{ConstraintSet, Error, Particles, Plane, Vec3, Xpbd};
use temper_core::Budget;

use crate::FRAME;

/// The particle state of a scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// Positions, in metres.
    pub positions: Vec<Vec3<f64>>,
    /// Solver scratch: positions at the start of a substep.
    previous: Vec<Vec3<f64>>,
    /// Velocities, in metres per second.
    pub velocities: Vec<Vec3<f64>>,
    /// Inverse masses; zero pins a particle.
    pub inverse_masses: Vec<f64>,
}

/// What a run of frames cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameStats {
    /// Frames run.
    pub frames: u32,
    /// Fewest substeps any frame took.
    pub min_substeps: u32,
    /// Most substeps any frame took.
    pub max_substeps: u32,
    /// Most work units any frame spent.
    pub max_work: u64,
}

impl Body {
    /// Particles at rest at `positions` with the given inverse masses.
    #[must_use]
    pub fn new(positions: Vec<Vec3<f64>>, inverse_masses: Vec<f64>) -> Self {
        let count = positions.len();

        Self {
            positions,
            previous: vec![[0.0; 3]; count],
            velocities: vec![[0.0; 3]; count],
            inverse_masses,
        }
    }

    /// Lends the state to the solver.
    ///
    /// # Panics
    ///
    /// Panics if the vectors have different lengths or an inverse mass is negative, which
    /// the scene constructors rule out.
    pub fn particles(&mut self) -> Particles<'_, f64> {
        Particles::new(
            &mut self.positions,
            &mut self.previous,
            &mut self.velocities,
            &self.inverse_masses,
        )
        .expect("scene bodies are consistent by construction")
    }

    /// Runs `frames` frames, each with a fresh budget of `frame_budget` work units, or
    /// unlimited if `None`.
    ///
    /// # Errors
    ///
    /// Any error of [`Xpbd::step`].
    pub fn run<C: ConstraintSet<f64>>(
        &mut self,
        solver: &Xpbd<f64>,
        constraints: &mut C,
        planes: &[Plane<f64>],
        frames: u32,
        frame_budget: Option<u64>,
    ) -> Result<FrameStats, Error> {
        let mut stats = FrameStats {
            min_substeps: u32::MAX,
            ..FrameStats::default()
        };

        for _ in 0..frames {
            let mut budget = Budget::WorkUnits(frame_budget.unwrap_or(u64::MAX));
            let report = solver.step(
                &mut self.particles(),
                constraints,
                planes,
                FRAME,
                &mut budget,
            )?;

            stats.frames += 1;
            stats.min_substeps = stats.min_substeps.min(report.substeps);
            stats.max_substeps = stats.max_substeps.max(report.substeps);
            stats.max_work = stats.max_work.max(report.spent.work_units);
        }

        Ok(stats)
    }

    /// The lowest height of any particle, in metres.
    #[must_use]
    pub fn lowest(&self) -> f64 {
        self.positions
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
    }

    /// The highest speed of any particle, in metres per second.
    #[must_use]
    pub fn top_speed(&self) -> f64 {
        self.velocities
            .iter()
            .map(|v| length(*v))
            .fold(0.0, f64::max)
    }
}

/// The Euclidean length of a vector, with the `libm` square root of `femto-core`.
pub(crate) fn length(v: Vec3<f64>) -> f64 {
    Scalar::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

/// The distance between two points.
pub(crate) fn distance(a: Vec3<f64>, b: Vec3<f64>) -> f64 {
    length([b[0] - a[0], b[1] - a[1], b[2] - a[2]])
}
