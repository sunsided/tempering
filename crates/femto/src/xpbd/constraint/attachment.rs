//! The attachment of a particle to a point in space.

use crate::Scalar;

use super::Constraint;
use crate::xpbd::Vec3;
use crate::xpbd::vector::{norm, scale, sub};

/// Pulls a particle to a target point: `C = |x - target|`.
///
/// With zero compliance it pins the particle (as an inverse mass of zero would, but it can
/// be released or moved per frame by editing the target); with a positive one it is a
/// zero-length spring, a mouse handle for example.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attachment<S> {
    /// The attached particle.
    pub particle: usize,
    /// Where it is pulled to, in metres.
    pub target: Vec3<S>,
    /// Compliance, in metres per newton.
    pub compliance: S,
}

impl<S: Scalar> Constraint<S, 1> for Attachment<S> {
    fn particles(&self) -> [usize; 1] {
        [self.particle]
    }

    fn compliance(&self) -> S {
        self.compliance
    }

    fn evaluate(&self, positions: &[Vec3<S>; 1]) -> Option<(S, [Vec3<S>; 1])> {
        let offset = sub(positions[0], self.target);
        let length = norm(offset);

        if length <= S::EPSILON {
            return None;
        }

        Some((length, [scale(offset, S::ONE / length)]))
    }
}
