//! The particle state XPBD integrates: positions, velocities and inverse masses.

use crate::{Error, Scalar, ensure_len};

use crate::xpbd::Vec3;

/// The state of a particle system, borrowed from the caller.
///
/// All four slices have one entry per particle. A particle with an inverse mass of zero is
/// kinematic: the solver never moves it, constraints treat it as infinitely heavy, and the
/// caller may animate it by writing its position between steps.
#[derive(Debug)]
pub struct Particles<'a, S> {
    /// Current positions, in metres.
    pub(crate) positions: &'a mut [Vec3<S>],
    /// Positions at the start of the current substep. Scratch for the solver; contents on
    /// entry do not matter.
    pub(crate) previous: &'a mut [Vec3<S>],
    /// Velocities, in metres per second.
    pub(crate) velocities: &'a mut [Vec3<S>],
    /// Inverse masses, in one per kilogram. Never negative.
    pub(crate) inverse_masses: &'a [S],
}

impl<'a, S: Scalar> Particles<'a, S> {
    /// Combines the four per-particle slices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the slices differ in length and a wrapped
    /// [`InvalidParameter`](tempering_core::Error::InvalidParameter) if an inverse mass is
    /// negative or not finite.
    pub fn new(
        positions: &'a mut [Vec3<S>],
        previous: &'a mut [Vec3<S>],
        velocities: &'a mut [Vec3<S>],
        inverse_masses: &'a [S],
    ) -> Result<Self, Error> {
        let count = positions.len();
        ensure_len(count, previous.len())?;
        ensure_len(count, velocities.len())?;
        ensure_len(count, inverse_masses.len())?;

        let valid = inverse_masses
            .iter()
            .all(|w| w.is_finite() && *w >= S::ZERO);

        if !valid {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self {
            positions,
            previous,
            velocities,
            inverse_masses,
        })
    }

    /// Number of particles.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` if there are no particles.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The current positions.
    #[must_use]
    pub const fn positions(&self) -> &[Vec3<S>] {
        self.positions
    }

    /// The current positions, for kinematic animation between steps.
    #[must_use]
    pub const fn positions_mut(&mut self) -> &mut [Vec3<S>] {
        self.positions
    }

    /// The current velocities.
    #[must_use]
    pub const fn velocities(&self) -> &[Vec3<S>] {
        self.velocities
    }

    /// The inverse masses.
    #[must_use]
    pub const fn inverse_masses(&self) -> &[S] {
        self.inverse_masses
    }

    /// Kinetic energy `1/2 sum m |v|^2` of the dynamic particles, in joules.
    #[must_use]
    pub fn kinetic_energy(&self) -> S {
        let half = S::from_f64(0.5);

        self.velocities
            .iter()
            .zip(self.inverse_masses)
            .filter(|(_, w)| **w > S::ZERO)
            .fold(S::ZERO, |sum, (v, &w)| {
                sum + half * crate::xpbd::vector::dot(*v, *v) / w
            })
    }

    /// Gravitational potential energy `-sum m g . x` of the dynamic particles, in joules.
    #[must_use]
    pub fn gravity_energy(&self, gravity: Vec3<S>) -> S {
        self.positions
            .iter()
            .zip(self.inverse_masses)
            .filter(|(_, w)| **w > S::ZERO)
            .fold(S::ZERO, |sum, (x, &w)| {
                sum - crate::xpbd::vector::dot(gravity, *x) / w
            })
    }
}

#[cfg(test)]
mod tests {
    use super::Particles;
    use crate::Error;

    /// Mismatched lengths and negative inverse masses are rejected.
    #[test]
    fn validation() {
        let mut positions = [[0.0; 3]; 2];
        let mut previous = [[0.0; 3]; 2];
        let mut velocities = [[0.0; 3]; 2];

        assert!(matches!(
            Particles::new(&mut positions, &mut previous, &mut velocities, &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            Particles::new(&mut positions, &mut previous, &mut velocities, &[1.0, -1.0]),
            Err(Error::Core(tempering_core::Error::InvalidParameter))
        ));
    }

    /// Kinetic and gravitational energy skip kinematic particles.
    #[test]
    fn energies() {
        let mut positions = [[0.0, 2.0, 0.0], [0.0, 5.0, 0.0]];
        let mut previous = [[0.0; 3]; 2];
        let mut velocities = [[3.0, 0.0, 4.0], [1.0, 0.0, 0.0]];
        let particles =
            Particles::new(&mut positions, &mut previous, &mut velocities, &[0.5, 0.0]).unwrap();

        assert_eq!(particles.kinetic_energy(), 25.0);
        assert_eq!(particles.gravity_energy([0.0, -10.0, 0.0]), 40.0);
        assert_eq!(particles.len(), 2);
    }
}
