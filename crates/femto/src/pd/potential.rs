//! The function one step of projective dynamics minimizes.

use crate::Scalar;

use crate::pd::constraint::{dot, scale, sub};
use crate::pd::{Constraints, Vec3};

/// The incremental potential of one implicit Euler step:
/// `g(x) = 1 / (2 h^2) sum m |x - s|^2 + sum_i w_i / 2 |A_i x - P_i(A_i x)|^2`.
///
/// `s = x_n + h v_n + h^2 g` is the inertial target. The local-global iteration of
/// [`Pd`](crate::pd::Pd) never raises this value; with an exact global solve every iteration
/// lowers it until the projections stop changing. Its gradient is
/// `M / h^2 (x - s) + sum_i w_i A_i^T (A_i x - P_i(A_i x))`, because each projection is a
/// closest point and the gradient of a squared distance to a set is twice the offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncrementalPotential<'a, S> {
    /// Node masses, in kilograms.
    pub masses: &'a [S],
    /// The inertial target, one per node.
    pub inertial: &'a [Vec3<S>],
    /// Time step, in seconds.
    pub dt: S,
    /// The constraints.
    pub constraints: Constraints<'a, S>,
}

impl<S: Scalar> IncrementalPotential<'_, S> {
    /// The value at `positions`, in joules.
    #[must_use]
    pub fn value(&self, positions: &[Vec3<S>]) -> S {
        let factor = S::from_f64(0.5) / (self.dt * self.dt);
        let inertia = positions.iter().zip(self.inertial).zip(self.masses).fold(
            S::ZERO,
            |sum, ((&x, &s), &m)| {
                let gap = sub(x, s);

                sum + factor * m * dot(gap, gap)
            },
        );

        inertia + self.constraints.energy(positions)
    }

    /// Writes the gradient at `positions` into `out`, one vector per node.
    pub fn gradient(&self, positions: &[Vec3<S>], out: &mut [Vec3<S>]) {
        let factor = S::ONE / (self.dt * self.dt);

        for (((entry, &x), &s), &m) in out
            .iter_mut()
            .zip(positions)
            .zip(self.inertial)
            .zip(self.masses)
        {
            *entry = scale(sub(x, s), factor * m);
        }

        self.constraints.add_gradient(positions, out);
    }
}
