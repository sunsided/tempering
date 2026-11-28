//! A block of tetrahedra dropped onto the ground.

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use femto::xpbd::{Constraint, Distance, Error, Group, Plane, Vec3, Volume, Xpbd, XpbdConfig};

use crate::rope::count;
use crate::{Body, FrameStats};

/// A box of `nx x ny x nz` unit cells, six tetrahedra each, with edge and volume
/// constraints.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftBody {
    /// The particles: the corners of the cells.
    pub body: Body,
    /// One distance constraint per unique tetrahedron edge.
    edges: Vec<Distance<f64>>,
    /// One volume constraint per tetrahedron.
    volumes: Vec<Volume<f64>>,
}

/// What a soft-body run produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftBodySummary {
    /// Total volume at the end over the rest volume.
    pub volume_ratio: f64,
    /// Lowest height at the end, in metres. Zero is the ground.
    pub lowest: f64,
    /// Highest height at the end, in metres.
    pub highest: f64,
    /// Highest particle speed at the end, in metres per second.
    pub top_speed: f64,
    /// Substeps and work per frame.
    pub frames: FrameStats,
}

/// The six tetrahedra of a cube, one per path from corner 0 to corner 7 along the axes.
/// Corners are numbered `x + 2 y + 4 z`.
const KUHN: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

impl SoftBody {
    /// A block of `cells` unit cells of `size` metres, with its lowest face at `height`,
    /// total mass `mass` kilograms, and the given compliances for edges and volumes.
    #[must_use]
    pub fn new(cells: [usize; 3], size: f64, height: f64, mass: f64, compliance: [f64; 2]) -> Self {
        let [nx, ny, nz] = cells;
        let node = |x: usize, y: usize, z: usize| x + (nx + 1) * (y + (ny + 1) * z);
        let positions: Vec<Vec3<f64>> = (0..(nx + 1) * (ny + 1) * (nz + 1))
            .map(|k| {
                let (x, rest) = (k % (nx + 1), k / (nx + 1));
                let (y, z) = (rest % (ny + 1), rest / (ny + 1));

                [size * count(x), height + size * count(y), size * count(z)]
            })
            .collect();

        let mut tets = Vec::new();

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let corner = |c: usize| node(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2 & 1));
                    tets.extend(KUHN.iter().map(|tet| oriented(&positions, tet.map(corner))));
                }
            }
        }

        let volumes = tets
            .iter()
            .map(|&tet| Volume::at_rest(&positions, tet, compliance[1]))
            .collect();
        let edges = unique_edges(&tets)
            .into_iter()
            .map(|(a, b)| Distance::at_rest(&positions, a, b, compliance[0]))
            .collect();
        let inverse_masses = vec![count(positions.len()) / mass; positions.len()];

        Self {
            body: Body::new(positions, inverse_masses),
            edges,
            volumes,
        }
    }

    /// Number of tetrahedra.
    #[must_use]
    pub fn tetrahedra(&self) -> usize {
        self.volumes.len()
    }

    /// Six times the total signed volume at the current positions, in cubic metres.
    fn six_volume(&self) -> f64 {
        self.volumes
            .iter()
            .map(|v| {
                let at = v.particles.map(|i| self.body.positions[i]);

                v.rest + v.evaluate(&at).map_or(0.0, |(c, _)| c)
            })
            .sum()
    }

    /// Simulates `frames` frames over the ground at height zero.
    ///
    /// # Errors
    ///
    /// Any error of [`Xpbd::new`] or [`Xpbd::step`].
    pub fn simulate(&mut self, frames: u32, substeps: u32) -> Result<SoftBodySummary, Error> {
        let solver = Xpbd::new(XpbdConfig {
            substeps,
            damping: 1.0,
            ..XpbdConfig::new()
        })?;
        let rest = self.volumes.iter().map(|v| v.rest).sum::<f64>();
        let (edges, volumes) = (self.edges.clone(), self.volumes.clone());
        let (mut l1, mut l2) = (vec![0.0; edges.len()], vec![0.0; volumes.len()]);
        let mut set = (Group::new(&edges, &mut l1)?, Group::new(&volumes, &mut l2)?);
        let ground = [Plane::ground(0.0, 0.6)];

        let frames = self.body.run(&solver, &mut set, &ground, frames, None)?;

        Ok(SoftBodySummary {
            volume_ratio: self.six_volume() / rest,
            lowest: self.body.lowest(),
            highest: self
                .body
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f64::NEG_INFINITY, f64::max),
            top_speed: self.body.top_speed(),
            frames,
        })
    }
}

/// Swaps two vertices of `tet` if its volume at `positions` is negative.
fn oriented(positions: &[Vec3<f64>], tet: [usize; 4]) -> [usize; 4] {
    let volume = Volume::at_rest(positions, tet, 0.0).rest;

    if volume < 0.0 {
        [tet[0], tet[2], tet[1], tet[3]]
    } else {
        tet
    }
}

/// The edges of all tetrahedra, each once, as ordered pairs.
fn unique_edges(tets: &[[usize; 4]]) -> BTreeSet<(usize, usize)> {
    let mut edges = BTreeSet::new();

    for tet in tets {
        for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            edges.insert((tet[a].min(tet[b]), tet[a].max(tet[b])));
        }
    }

    edges
}
