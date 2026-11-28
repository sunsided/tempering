//! The XPBD time step: substeps of prediction, constraint projection and velocity update.

#[cfg(test)]
mod tests;

use crate::{Error, Scalar};
use tempering_core::{Budget, Work};

use crate::xpbd::collision::Plane;
use crate::xpbd::vector::{add, scale, sub};
use crate::xpbd::{ConstraintSet, Particles, Vec3};

/// Parameters of an [`Xpbd`] solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XpbdConfig<S> {
    /// Substeps per [`Xpbd::step`]. More substeps make stiff constraints converge better
    /// than more iterations do (Macklin et al. 2019, "Small Steps in Physics Simulation").
    /// At least one.
    pub substeps: u32,
    /// Projection sweeps over all constraints per substep. One is usually right with
    /// enough substeps. At least one.
    pub iterations: u32,
    /// Gravitational acceleration, in metres per second squared.
    pub gravity: Vec3<S>,
    /// Velocity damping rate, in one per second: velocities shrink by the fraction
    /// `damping * h` per substep, which over a step approaches `exp(-damping * dt)` for any
    /// substep count. Zero keeps the motion undamped. Where `damping * h` exceeds one, as
    /// when a tight budget leaves few long substeps, the velocity is set to zero instead of
    /// reversed.
    pub damping: S,
}

impl<S: Scalar> XpbdConfig<S> {
    /// Ten substeps, one iteration, gravity of 9.81 m/s^2 along negative y, no damping.
    #[must_use]
    pub fn new() -> Self {
        Self {
            substeps: 10,
            iterations: 1,
            gravity: [S::ZERO, S::from_f64(-9.81), S::ZERO],
            damping: S::ZERO,
        }
    }
}

impl<S: Scalar> Default for XpbdConfig<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// What one [`Xpbd::step`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepReport {
    /// Substeps taken. Fewer than configured if the budget did not allow all of them; zero
    /// if it did not allow one, in which case the state is unchanged.
    pub substeps: u32,
    /// Work charged to the budget.
    pub spent: Work,
}

impl StepReport {
    /// Returns `true` if the step advanced time.
    #[must_use]
    pub const fn advanced(&self) -> bool {
        self.substeps > 0
    }
}

/// An extended position-based dynamics solver.
///
/// Each [`step`](Self::step) advances the particles by `dt` in substeps of `h = dt / k`:
///
/// ```mermaid
/// flowchart LR
///     P[predict: v += h g, x += h v] --> R[reset multipliers]
///     R --> C[project constraints, then contacts; iterations times]
///     C --> V[velocities from positions, damping]
///     V -->|next substep| P
/// ```
///
/// # Budget
///
/// A substep costs one step and `iterations * (constraints + planes * particles) +
/// particles` work units; evaluations are not used. If the budget does not cover the
/// configured substeps, the step takes as many as it can afford, each correspondingly
/// longer, so a frame always advances by `dt` and only loses accuracy. That is the
/// graceful degradation a game wants from a frame budget; XPBD's compliance is defined per
/// unit time, so the material does not get softer or stiffer with fewer substeps, only less
/// converged. A budget that does not cover a single substep leaves the state unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xpbd<S> {
    /// Parameters of every step.
    config: XpbdConfig<S>,
}

impl<S: Scalar> Xpbd<S> {
    /// Creates a solver.
    ///
    /// # Errors
    ///
    /// Returns a wrapped [`InvalidParameter`](tempering_core::Error::InvalidParameter) if
    /// `substeps` or `iterations` is zero, or gravity or damping is not finite or damping
    /// is negative.
    pub fn new(config: XpbdConfig<S>) -> Result<Self, Error> {
        let valid = config.substeps > 0
            && config.iterations > 0
            && config.gravity.iter().all(|g| g.is_finite())
            && config.damping.is_finite()
            && config.damping >= S::ZERO;

        if !valid {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self { config })
    }

    /// The parameters.
    #[must_use]
    pub const fn config(&self) -> &XpbdConfig<S> {
        &self.config
    }

    /// The work one substep costs for a scene of this size.
    #[must_use]
    pub fn substep_cost(&self, particles: usize, constraints: usize, planes: usize) -> Work {
        let sweep = constraints.saturating_add(planes.saturating_mul(particles));
        let units = u64::try_from(sweep)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(self.config.iterations))
            .saturating_add(u64::try_from(particles).unwrap_or(u64::MAX));

        Work::new(1, 0, units)
    }

    /// Advances the particles by `dt` seconds under the constraints and contact planes.
    ///
    /// # Errors
    ///
    /// - A wrapped [`InvalidParameter`](tempering_core::Error::InvalidParameter) if `dt` is
    ///   not positive and finite, a plane has a normal that is not of unit length, or a
    ///   compliance is invalid.
    /// - [`Error::InvalidStructure`] if a constraint refers to a particle that does not
    ///   exist.
    ///
    /// Nothing is changed when an error is returned.
    pub fn step<C: ConstraintSet<S>>(
        &self,
        particles: &mut Particles<'_, S>,
        constraints: &mut C,
        planes: &[Plane<S>],
        dt: S,
        budget: &mut Budget,
    ) -> Result<StepReport, Error> {
        constraints.validate(particles.len())?;

        let cost = self.substep_cost(particles.len(), constraints.len(), planes.len());
        let substeps = affordable(budget, cost, self.config.substeps);
        check_step(planes, dt)?;

        let mut spent = Work::ZERO;

        if substeps == 0 {
            return Ok(StepReport { substeps, spent });
        }

        let h = dt / S::from_f64(f64::from(substeps));

        for _ in 0..substeps {
            budget.charge(cost).map_err(Error::Core)?;
            spent = spent.saturating_add(cost);
            self.substep(particles, constraints, planes, h);
        }

        Ok(StepReport { substeps, spent })
    }

    /// One substep of length `h`.
    fn substep<C: ConstraintSet<S>>(
        &self,
        particles: &mut Particles<'_, S>,
        constraints: &mut C,
        planes: &[Plane<S>],
        h: S,
    ) {
        self.predict(particles, h);
        constraints.reset();

        for _ in 0..self.config.iterations {
            constraints.project(particles.positions, particles.inverse_masses, h * h);
            resolve_contacts(particles, planes);
        }

        self.update_velocities(particles, h);
    }

    /// Saves the positions and moves the dynamic particles along their velocities after
    /// applying gravity.
    fn predict(&self, particles: &mut Particles<'_, S>, h: S) {
        let gravity = scale(self.config.gravity, h);

        for (((x, previous), v), &w) in particles
            .positions
            .iter_mut()
            .zip(particles.previous.iter_mut())
            .zip(particles.velocities.iter_mut())
            .zip(particles.inverse_masses)
        {
            *previous = *x;

            if w > S::ZERO {
                *v = add(*v, gravity);
                *x = add(*x, scale(*v, h));
            }
        }
    }

    /// Derives the velocities from the motion over the substep and damps them.
    fn update_velocities(&self, particles: &mut Particles<'_, S>, h: S) {
        let inverse = S::ONE / h;
        let keep = (S::ONE - self.config.damping * h).max(S::ZERO);

        for (((v, &x), &previous), &w) in particles
            .velocities
            .iter_mut()
            .zip(particles.positions.iter())
            .zip(particles.previous.iter())
            .zip(particles.inverse_masses)
        {
            if w > S::ZERO {
                *v = scale(sub(x, previous), inverse * keep);
            }
        }
    }
}

/// Rejects a time step or plane set the solver cannot integrate.
///
/// The check does not depend on the number of substeps, so a frame budget never turns
/// valid parameters into an error.
fn check_step<S: Scalar>(planes: &[Plane<S>], dt: S) -> Result<(), Error> {
    let valid = dt.is_finite() && dt > S::ZERO && planes.iter().all(Plane::is_valid);

    if !valid {
        return Err(Error::Core(tempering_core::Error::InvalidParameter));
    }

    Ok(())
}

/// Resolves every plane contact of every dynamic particle.
fn resolve_contacts<S: Scalar>(particles: &mut Particles<'_, S>, planes: &[Plane<S>]) {
    if planes.is_empty() {
        return;
    }

    for ((x, &previous), &w) in particles
        .positions
        .iter_mut()
        .zip(particles.previous.iter())
        .zip(particles.inverse_masses)
    {
        if w > S::ZERO {
            for plane in planes {
                plane.resolve(x, previous);
            }
        }
    }
}

/// Number of substeps of `cost` that `budget` covers, at most `wanted`.
fn affordable(budget: &Budget, cost: Work, wanted: u32) -> u32 {
    let per_substep = budget.relevant(cost);

    if per_substep == 0 {
        return wanted;
    }

    let count = budget.remaining() / per_substep;

    u32::try_from(count).unwrap_or(u32::MAX).min(wanted)
}
