//! A rope of rigid links, pinned at one end and released horizontally.

use alloc::vec;
use alloc::vec::Vec;

use femto::xpbd::{Distance, Error, Group, Vec3, Xpbd, XpbdConfig};

use crate::Body;
use crate::body::distance;

/// A chain of particles joined by inextensible links, pinned at the first particle.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    /// The particles.
    pub body: Body,
    /// One link per segment.
    links: Vec<Distance<f64>>,
}

/// What a rope run produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeSummary {
    /// Largest relative deviation of a link from its rest length at the end.
    pub max_stretch: f64,
    /// Total mechanical energy at the start, in joules.
    pub initial_energy: f64,
    /// Total mechanical energy at the end, in joules.
    pub final_energy: f64,
    /// Height of the free end at the end, in metres.
    pub end_height: f64,
}

impl Rope {
    /// A horizontal rope of `segments` links over `length` metres with total mass `mass`
    /// kilograms.
    #[must_use]
    pub fn new(segments: usize, length: f64, mass: f64) -> Self {
        let spacing = length / count(segments);
        let positions: Vec<Vec3<f64>> = (0..=segments)
            .map(|i| [spacing * count(i), 0.0, 0.0])
            .collect();
        let mut inverse_masses = vec![count(segments) / mass; segments + 1];
        inverse_masses[0] = 0.0;
        let links = (0..segments)
            .map(|i| Distance::at_rest(&positions, i, i + 1, 0.0))
            .collect();

        Self {
            body: Body::new(positions, inverse_masses),
            links,
        }
    }

    /// Kinetic plus gravitational energy, in joules.
    fn energy(&mut self, gravity: Vec3<f64>) -> f64 {
        let particles = self.body.particles();

        particles.kinetic_energy() + particles.gravity_energy(gravity)
    }

    /// Simulates `frames` frames with `substeps` substeps and no damping.
    ///
    /// # Errors
    ///
    /// Any error of [`Xpbd::new`] or [`Xpbd::step`].
    pub fn simulate(&mut self, frames: u32, substeps: u32) -> Result<RopeSummary, Error> {
        let config = XpbdConfig {
            substeps,
            ..XpbdConfig::new()
        };
        let solver = Xpbd::new(config)?;
        let initial_energy = self.energy(config.gravity);
        let mut lambdas = vec![0.0; self.links.len()];
        let links = self.links.clone();
        let mut group = Group::new(&links, &mut lambdas)?;

        self.body.run(&solver, &mut group, &[], frames, None)?;

        Ok(RopeSummary {
            max_stretch: self.max_stretch(),
            initial_energy,
            final_energy: self.energy(config.gravity),
            end_height: self.body.positions[self.links.len()][1],
        })
    }

    /// Largest relative deviation of a link from its rest length.
    fn max_stretch(&self) -> f64 {
        self.links
            .iter()
            .map(|link| {
                let [a, b] = link.particles;
                let now = distance(self.body.positions[a], self.body.positions[b]);

                (now - link.rest).abs() / link.rest
            })
            .fold(0.0, f64::max)
    }
}

/// Converts a small count to a float.
pub(crate) fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("scene sizes fit into 32 bits"))
}
