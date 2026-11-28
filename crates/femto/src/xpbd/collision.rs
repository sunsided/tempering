//! Contact with static planes, with position-based friction.

use crate::Scalar;

use crate::xpbd::Vec3;
use crate::xpbd::vector::{dot, norm, scale, sub};

/// A static half-space `normal . x >= offset` that particles cannot enter.
///
/// Contacts are rigid and resolved per particle after the constraints of each iteration:
/// a particle below the plane is moved onto it along the normal, and its tangential motion
/// over the substep is reduced by Coulomb friction, removed entirely while it is below
/// `friction` times the penetration depth (static friction).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane<S> {
    /// Outward unit normal.
    pub normal: Vec3<S>,
    /// Signed distance of the plane from the origin along the normal, in metres.
    pub offset: S,
    /// Friction coefficient, dimensionless. Zero is frictionless.
    pub friction: S,
}

impl<S: Scalar> Plane<S> {
    /// The horizontal ground `y >= height` with friction `friction`, for a y-up world.
    #[must_use]
    pub const fn ground(height: S, friction: S) -> Self {
        Self {
            normal: [S::ZERO, S::ONE, S::ZERO],
            offset: height,
            friction,
        }
    }

    /// Returns `true` if the normal has unit length to within a few epsilons and the
    /// numbers are finite.
    pub(crate) fn is_valid(&self) -> bool {
        let length = norm(self.normal);
        let tolerance = S::from_f64(64.0) * S::EPSILON;

        (length - S::ONE).abs() <= tolerance
            && self.offset.is_finite()
            && self.friction.is_finite()
            && self.friction >= S::ZERO
    }

    /// Moves `position` out of the plane and applies friction to its motion since
    /// `previous`.
    pub(crate) fn resolve(&self, position: &mut Vec3<S>, previous: Vec3<S>) {
        let depth = self.offset - dot(self.normal, *position);

        if depth <= S::ZERO {
            return;
        }

        *position = crate::xpbd::vector::add(*position, scale(self.normal, depth));

        let motion = sub(*position, previous);
        let tangential = sub(motion, scale(self.normal, dot(motion, self.normal)));
        let slip = norm(tangential);
        let grip = self.friction * depth;

        if slip <= S::ZERO {
            return;
        }

        let removed = if slip <= grip { S::ONE } else { grip / slip };
        *position = sub(*position, scale(tangential, removed));
    }
}

#[cfg(test)]
mod tests {
    use super::Plane;

    /// A particle below the ground is lifted onto it.
    #[test]
    fn penetration_is_removed() {
        let plane = Plane::ground(0.0, 0.0);
        let mut position = [1.0, -0.25, 2.0];

        plane.resolve(&mut position, [1.0, 0.5, 2.0]);

        assert_eq!(position, [1.0, 0.0, 2.0]);
    }

    /// Static friction cancels small sliding; kinetic friction only slows large sliding.
    #[test]
    fn friction_holds_or_slows() {
        let plane = Plane::ground(0.0, 1.0);
        let mut sticking = [0.05_f64, -0.1, 0.0];
        let mut sliding = [1.0_f64, -0.1, 0.0];

        plane.resolve(&mut sticking, [0.0, 0.0, 0.0]);
        plane.resolve(&mut sliding, [0.0, 0.0, 0.0]);

        assert!(sticking[0].abs() < 1e-15);
        assert!((sliding[0] - 0.9).abs() < 1e-12, "{sliding:?}");
    }

    /// Points above the plane are left alone; skewed normals are invalid.
    #[test]
    fn above_and_validity() {
        let plane = Plane::ground(0.0, 0.5);
        let mut position = [0.0, 1.0, 0.0];

        plane.resolve(&mut position, [0.0, 2.0, 0.0]);

        assert_eq!(position, [0.0, 1.0, 0.0]);
        assert!(plane.is_valid());
        assert!(
            !Plane {
                normal: [0.0, 2.0, 0.0],
                ..plane
            }
            .is_valid()
        );
    }
}
