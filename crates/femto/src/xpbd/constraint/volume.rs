//! The volume constraint of a tetrahedron.

use crate::Scalar;

use super::Constraint;
use crate::xpbd::Vec3;
use crate::xpbd::vector::{cross, dot, sub};

/// Keeps the signed volume of a tetrahedron at its rest value:
/// `C = (x1 - x0) . ((x2 - x0) x (x3 - x0)) - 6 V_rest`.
///
/// `C` is six times the volume change, in cubic metres; the gradient is the area-weighted
/// face normal at each vertex. Together with [`Distance`](super::Distance) constraints on
/// the edges it gives the classic XPBD soft body. Unlike a distance constraint it also
/// pushes an inverted tetrahedron back out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Volume<S> {
    /// The four vertices, positively oriented at rest.
    pub particles: [usize; 4],
    /// Six times the rest volume, in cubic metres.
    pub rest: S,
    /// Compliance, in cubic metres squared per joule. Zero is incompressible.
    pub compliance: S,
}

/// Six times the signed volume of the tetrahedron `p`.
fn six_volume<S: Scalar>(p: &[Vec3<S>; 4]) -> S {
    dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0])))
}

impl<S: Scalar> Volume<S> {
    /// A constraint at the current volume of the tetrahedron `particles` in `positions`.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range for `positions`.
    #[must_use]
    pub fn at_rest(positions: &[Vec3<S>], particles: [usize; 4], compliance: S) -> Self {
        Self {
            particles,
            rest: six_volume(&particles.map(|index| positions[index])),
            compliance,
        }
    }
}

impl<S: Scalar> Constraint<S, 4> for Volume<S> {
    fn particles(&self) -> [usize; 4] {
        self.particles
    }

    fn compliance(&self) -> S {
        self.compliance
    }

    fn evaluate(&self, p: &[Vec3<S>; 4]) -> Option<(S, [Vec3<S>; 4])> {
        let g1 = cross(sub(p[2], p[0]), sub(p[3], p[0]));
        let g2 = cross(sub(p[3], p[0]), sub(p[1], p[0]));
        let g3 = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let g0 = [
            -(g1[0] + g2[0] + g3[0]),
            -(g1[1] + g2[1] + g3[1]),
            -(g1[2] + g2[2] + g3[2]),
        ];

        Some((six_volume(p) - self.rest, [g0, g1, g2, g3]))
    }
}
