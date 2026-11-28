//! The distance constraint between two particles.

use crate::Scalar;

use super::Constraint;
use crate::xpbd::Vec3;
use crate::xpbd::vector::{norm, scale, sub};

/// Keeps two particles at a rest distance: `C = |x1 - x0| - rest`, or for a tether
/// `C = rest - |x1 - x0| >= 0`.
///
/// With zero compliance it is an inextensible link; with a positive one, a spring of
/// stiffness `1 / compliance` newtons per metre. As a [`tether`](Self::tether) it only
/// resists stretching beyond the rest length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distance<S> {
    /// The two particles.
    pub particles: [usize; 2],
    /// Rest distance, in metres. Non-negative.
    pub rest: S,
    /// Compliance, in metres per newton.
    pub compliance: S,
    /// `true` if the constraint only acts while stretched.
    pub tether: bool,
}

impl<S: Scalar> Distance<S> {
    /// A two-sided distance constraint.
    #[must_use]
    pub const fn new(a: usize, b: usize, rest: S, compliance: S) -> Self {
        Self {
            particles: [a, b],
            rest,
            compliance,
            tether: false,
        }
    }

    /// A constraint at the current distance of `a` and `b` in `positions`.
    ///
    /// # Panics
    ///
    /// Panics if `a` or `b` is not an index into `positions`.
    #[must_use]
    pub fn at_rest(positions: &[Vec3<S>], a: usize, b: usize, compliance: S) -> Self {
        Self::new(a, b, norm(sub(positions[b], positions[a])), compliance)
    }

    /// A one-sided version that lets the particles come closer but not part further than
    /// `rest`: a rope that can slacken, or a long-range attachment against overstretching.
    #[must_use]
    pub const fn tether(a: usize, b: usize, rest: S, compliance: S) -> Self {
        Self {
            particles: [a, b],
            rest,
            compliance,
            tether: true,
        }
    }
}

impl<S: Scalar> Constraint<S, 2> for Distance<S> {
    fn particles(&self) -> [usize; 2] {
        self.particles
    }

    fn compliance(&self) -> S {
        self.compliance
    }

    fn evaluate(&self, positions: &[Vec3<S>; 2]) -> Option<(S, [Vec3<S>; 2])> {
        let offset = sub(positions[1], positions[0]);
        let length = norm(offset);

        if length <= S::EPSILON {
            return None;
        }

        let direction = scale(offset, S::ONE / length);

        if self.tether {
            return Some((self.rest - length, [direction, scale(direction, -S::ONE)]));
        }

        Some((length - self.rest, [scale(direction, -S::ONE), direction]))
    }

    /// A tether is the inequality `rest - |x1 - x0| >= 0`; [`evaluate`](Self::evaluate)
    /// returns that sign for it.
    fn is_unilateral(&self) -> bool {
        self.tether
    }
}
