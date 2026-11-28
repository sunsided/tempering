//! A square cloth hanging from two corners, with stretch, shear and bending constraints.

use alloc::vec;
use alloc::vec::Vec;

use femto::xpbd::{Distance, Error, Group, Plane, Vec3, Xpbd, XpbdConfig};

use crate::body::distance;
use crate::rope::count;
use crate::{Body, FrameStats};

/// Compliances of the three constraint families of a cloth, in metres per newton.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compliances {
    /// Between horizontal and vertical neighbours. Small: cloth barely stretches.
    pub stretch: f64,
    /// Along the diagonals of each cell.
    pub shear: f64,
    /// Between particles two apart, the cheap bending model. Large: cloth folds easily.
    pub bend: f64,
}

impl Default for Compliances {
    /// `1e-6`, `1e-4` and `1e-2`: a cotton-like sheet.
    fn default() -> Self {
        Self {
            stretch: 1e-6,
            shear: 1e-4,
            bend: 1e-2,
        }
    }
}

/// A grid of `n x n` particles in the horizontal plane, pinned at two adjacent corners.
#[derive(Debug, Clone, PartialEq)]
pub struct Cloth {
    /// The particles.
    pub body: Body,
    /// Grid resolution along each side.
    n: usize,
    /// Stretch constraints.
    stretch: Vec<Distance<f64>>,
    /// Shear constraints.
    shear: Vec<Distance<f64>>,
    /// Bending constraints.
    bend: Vec<Distance<f64>>,
}

/// What a cloth run produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClothSummary {
    /// Largest relative stretch of a stretch constraint at the end.
    pub max_stretch: f64,
    /// Lowest height of the cloth at the end, in metres.
    pub lowest: f64,
    /// Highest particle speed at the end, in metres per second.
    pub top_speed: f64,
    /// Substeps and work per frame.
    pub frames: FrameStats,
}

impl Cloth {
    /// A cloth of `n x n` particles over `size` metres with a total mass of `mass`
    /// kilograms, at height `height`.
    ///
    /// # Panics
    ///
    /// Panics if `n < 3`.
    #[must_use]
    pub fn new(n: usize, size: f64, mass: f64, height: f64, compliances: Compliances) -> Self {
        assert!(n >= 3, "a cloth needs at least 3 x 3 particles");

        let spacing = size / count(n - 1);
        let positions: Vec<Vec3<f64>> = (0..n * n)
            .map(|k| [spacing * count(k % n), height, spacing * count(k / n)])
            .collect();
        let mut inverse_masses = vec![count(n * n) / mass; n * n];
        inverse_masses[0] = 0.0;
        inverse_masses[n - 1] = 0.0;

        let link = |pairs: &mut dyn Iterator<Item = (usize, usize)>, compliance: f64| {
            pairs
                .map(|(a, b)| Distance::at_rest(&positions, a, b, compliance))
                .collect::<Vec<_>>()
        };
        let stretch = link(&mut neighbours(n, 1, false), compliances.stretch);
        let shear = link(&mut neighbours(n, 1, true), compliances.shear);
        let bend = link(&mut neighbours(n, 2, false), compliances.bend);

        Self {
            body: Body::new(positions, inverse_masses),
            n,
            stretch,
            shear,
            bend,
        }
    }

    /// Number of constraints of all three families.
    #[must_use]
    pub fn constraint_count(&self) -> usize {
        self.stretch.len() + self.shear.len() + self.bend.len()
    }

    /// Grid resolution along each side.
    #[must_use]
    pub const fn resolution(&self) -> usize {
        self.n
    }

    /// Simulates `frames` frames over a ground plane at height zero, each within
    /// `frame_budget` work units if given.
    ///
    /// # Errors
    ///
    /// Any error of [`Xpbd::new`] or [`Xpbd::step`].
    pub fn simulate(
        &mut self,
        frames: u32,
        substeps: u32,
        frame_budget: Option<u64>,
    ) -> Result<ClothSummary, Error> {
        let solver = Xpbd::new(XpbdConfig {
            substeps,
            damping: 2.0,
            ..XpbdConfig::new()
        })?;
        let (stretch, shear, bend) = (self.stretch.clone(), self.shear.clone(), self.bend.clone());
        let (mut l1, mut l2, mut l3) = (
            vec![0.0; stretch.len()],
            vec![0.0; shear.len()],
            vec![0.0; bend.len()],
        );
        let mut set = (
            Group::new(&stretch, &mut l1)?,
            Group::new(&shear, &mut l2)?,
            Group::new(&bend, &mut l3)?,
        );
        let ground = [Plane::ground(0.0, 0.4)];

        let frames = self
            .body
            .run(&solver, &mut set, &ground, frames, frame_budget)?;

        Ok(ClothSummary {
            max_stretch: self.max_stretch(),
            lowest: self.body.lowest(),
            top_speed: self.body.top_speed(),
            frames,
        })
    }

    /// Largest relative stretch over the stretch constraints.
    fn max_stretch(&self) -> f64 {
        self.stretch
            .iter()
            .map(|link| {
                let [a, b] = link.particles;
                distance(self.body.positions[a], self.body.positions[b]) / link.rest - 1.0
            })
            .fold(0.0, f64::max)
    }
}

/// The index pairs `reach` apart along rows and columns, or along both diagonals of each
/// cell if `diagonal`.
fn neighbours(n: usize, reach: usize, diagonal: bool) -> impl Iterator<Item = (usize, usize)> {
    (0..n * n).flat_map(move |k| {
        let (column, row) = (k % n, k / n);
        let right = column + reach < n;
        let down = row + reach < n;
        let left = column >= reach;

        let pairs: [Option<(usize, usize)>; 2] = if diagonal {
            [
                (right && down).then(|| (k, k + reach * n + reach)),
                (left && down).then(|| (k, k + reach * n - reach)),
            ]
        } else {
            [
                right.then(|| (k, k + reach)),
                down.then(|| (k, k + reach * n)),
            ]
        };

        pairs.into_iter().flatten()
    })
}
