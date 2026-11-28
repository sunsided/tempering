//! Implicit time integration: every step is one minimization.

use crate::boundary::DofMask;
use crate::operator::{JacobianAction, ResidualOperator, split_scratch};
use crate::{Error, Scalar, ensure_len};
use tempering_core::{Budget, Progress, StopReason};

use crate::dynamics::{Newton, NewtonConfig, NewtonStats, Objective};

/// The time integration scheme.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Scheme<S> {
    /// Backward Euler: first order, unconditionally stable, strongly damping. The robust
    /// default for games.
    ImplicitEuler,
    /// The Newmark family with parameters `beta` and `gamma`.
    ///
    /// Unconditionally stable for linear problems if `gamma >= 1/2` and
    /// `beta >= (gamma + 1/2)^2 / 4`. `gamma = 1/2` is second order and adds no numerical
    /// damping; larger values damp high frequencies.
    Newmark {
        /// Weight of the new acceleration in the position update. Positive.
        beta: S,
        /// Weight of the new acceleration in the velocity update. In `[0, 1]`.
        gamma: S,
    },
}

impl<S: Scalar> Scheme<S> {
    /// The average acceleration (trapezoidal) method, Newmark with `beta = 1/4` and
    /// `gamma = 1/2`: second order and energy conserving for linear problems.
    #[must_use]
    pub fn trapezoidal() -> Self {
        Self::Newmark {
            beta: S::from_f64(0.25),
            gamma: S::from_f64(0.5),
        }
    }

    /// Returns `true` if the parameters are in their valid range.
    fn is_valid(&self) -> bool {
        match *self {
            Self::ImplicitEuler => true,
            Self::Newmark { beta, gamma } => {
                beta > S::ZERO && beta.is_finite() && gamma >= S::ZERO && gamma <= S::ONE
            }
        }
    }
}

/// How the new position determines the new acceleration and velocity:
/// `a = acceleration * (x - target)` and `v = drift + velocity * (x - target)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Coefficients<S> {
    /// Factor from the position correction to the new acceleration.
    acceleration: S,
    /// Factor from the position correction to the new velocity.
    velocity: S,
}

/// The motion state of a body, borrowed from the caller. All three slices have one entry
/// per degree of freedom.
#[derive(Debug)]
pub struct State<'a, S> {
    /// Current positions.
    pub positions: &'a mut [S],
    /// Current velocities.
    pub velocities: &'a mut [S],
    /// Current accelerations. Only read by [`Scheme::Newmark`]; start with zeros, or with
    /// the accelerations that balance the initial forces.
    pub accelerations: &'a mut [S],
}

/// The incremental potential of one time step.
///
/// Its minimizer is the position at the end of the step. With the position correction
/// `d = x - target`, lumped masses `m` and `inertia = c_a + damping * c_v`:
///
/// ```text
/// Phi(x) = sum_i m_i * (inertia / 2 * d_i^2 + damping * drift_i * d_i) + E(x) - f . x
/// ```
///
/// The gradient is `M a + damping * M v + grad E - f` with the new acceleration and velocity
/// of the scheme, which is the equation of motion.
#[derive(Debug, Clone, Copy)]
struct TimeStep<'a, S, P> {
    /// The stored energy of the body.
    potential: &'a P,
    /// Lumped mass of every degree of freedom.
    mass: &'a [S],
    /// External force on every degree of freedom.
    load: &'a [S],
    /// The position the body would reach without forces.
    target: &'a [S],
    /// The part of the new velocity that does not depend on the new position.
    drift: &'a [S],
    /// `c_a + damping * c_v`.
    inertia: S,
    /// Mass-proportional damping coefficient, per unit time.
    damping: S,
}

impl<S: Scalar, P: Objective<S>> ResidualOperator<S> for TimeStep<'_, S, P> {
    fn dim(&self) -> usize {
        self.potential.dim()
    }

    fn scratch_len(&self) -> usize {
        self.potential.scratch_len()
    }

    fn residual(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        self.potential.residual(x, out, scratch)?;

        for (index, entry) in out.iter_mut().enumerate() {
            let correction = x[index] - self.target[index];
            let inertial = self.inertia * correction + self.damping * self.drift[index];

            *entry += self.mass[index] * inertial - self.load[index];
        }

        Ok(())
    }
}

impl<S: Scalar, P: Objective<S>> JacobianAction<S> for TimeStep<'_, S, P> {
    fn apply_jacobian(
        &self,
        x: &[S],
        direction: &[S],
        out: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error> {
        self.potential.apply_jacobian(x, direction, out, scratch)?;

        for ((entry, &mass), &change) in out.iter_mut().zip(self.mass).zip(direction) {
            *entry += self.inertia * mass * change;
        }

        Ok(())
    }
}

impl<S: Scalar, P: Objective<S>> Objective<S> for TimeStep<'_, S, P> {
    fn value(&self, x: &[S], scratch: &mut [S]) -> Result<S, Error> {
        let half = S::from_f64(0.5);
        let mut value = self.potential.value(x, scratch)?;

        for (index, &position) in x.iter().enumerate() {
            let correction = position - self.target[index];
            let inertial = half * self.inertia * correction + self.damping * self.drift[index];

            value += self.mass[index] * inertial * correction - self.load[index] * position;
        }

        Ok(value)
    }

    fn hessian_diagonal(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        self.potential.hessian_diagonal(x, out, scratch)?;

        for (entry, &mass) in out.iter_mut().zip(self.mass) {
            *entry += self.inertia * mass;
        }

        Ok(())
    }
}

/// An implicit time integrator for a body with lumped masses.
///
/// Each call of [`advance`](Self::advance) works on one time step: it minimizes the
/// incremental potential of the step with [`Newton`], then updates velocities and
/// accelerations. Because the step is a minimization with a line search, large steps stay
/// stable even for stiff or strongly nonlinear materials; accuracy, not stability, limits
/// the step size.
///
/// Mass-proportional damping adds the force `-damping * M v`.
///
/// # Budget
///
/// A step that does not fit the budget returns [`StopReason::BudgetExhausted`]; calling
/// again with the same arguments continues it. [`StopReason::Converged`] and
/// [`StopReason::Completed`] both mean that the step was committed, the latter that Newton
/// stopped at its iteration limit first. In a game loop a committed approximate step is
/// usually preferable to no step.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::IntegratorParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct Integrator<S> {
    /// The scheme.
    scheme: Scheme<S>,
    /// The time step.
    dt: S,
    /// Mass-proportional damping coefficient, per unit time.
    damping: S,
    /// The nonlinear solver of the current step.
    newton: Newton<S>,
    /// `true` while a step is in progress and the predictors in the workspace are valid.
    stepping: bool,
}

impl<S: Scalar> Integrator<S> {
    /// Creates an integrator with time step `dt` and mass-proportional `damping`.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if `dt`
    /// is not positive and finite, `damping` is negative or not finite, or the scheme or
    /// Newton parameters are out of range.
    pub fn new(
        scheme: Scheme<S>,
        dt: S,
        damping: S,
        newton: NewtonConfig<S>,
    ) -> Result<Self, Error> {
        let valid = scheme.is_valid()
            && dt > S::ZERO
            && dt.is_finite()
            && damping >= S::ZERO
            && damping.is_finite();

        if !valid {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self {
            scheme,
            dt,
            damping,
            newton: Newton::new(newton)?,
            stepping: false,
        })
    }

    /// The time step.
    #[must_use]
    pub const fn dt(&self) -> S {
        self.dt
    }

    /// Statistics of the Newton solve of the current or last step.
    #[must_use]
    pub const fn newton_stats(&self) -> &NewtonStats<S> {
        self.newton.stats()
    }

    /// Returns the workspace length [`advance`](Self::advance) needs for `potential`: eleven
    /// vectors plus twice the potential's scratch.
    #[must_use]
    pub fn workspace_len<P: Objective<S>>(potential: &P) -> usize {
        2 * potential.dim() + Newton::<S>::workspace_len(potential)
    }

    /// Returns the factors that turn a position correction into the new acceleration and
    /// velocity.
    fn coefficients(&self) -> Coefficients<S> {
        match self.scheme {
            Scheme::ImplicitEuler => Coefficients {
                acceleration: S::ONE / (self.dt * self.dt),
                velocity: S::ONE / self.dt,
            },
            Scheme::Newmark { beta, gamma } => Coefficients {
                acceleration: S::ONE / (beta * self.dt * self.dt),
                velocity: gamma / (beta * self.dt),
            },
        }
    }

    /// Writes the force-free position and the position-independent part of the new velocity
    /// for one degree of freedom.
    fn predict(&self, position: S, velocity: S, acceleration: S) -> (S, S) {
        match self.scheme {
            Scheme::ImplicitEuler => (position + self.dt * velocity, velocity),
            Scheme::Newmark { beta, gamma } => {
                let half = S::from_f64(0.5);

                (
                    position
                        + self.dt * velocity
                        + self.dt * self.dt * (half - beta) * acceleration,
                    velocity + self.dt * (S::ONE - gamma) * acceleration,
                )
            }
        }
    }

    /// Works on one time step for as long as `budget` allows.
    ///
    /// `potential` is the stored energy (an [`ElasticBody`](crate::dynamics::ElasticBody)), `mass` the
    /// lumped mass and `load` the external force of every degree of freedom. Degrees of
    /// freedom flagged in `constrained` keep their position; their velocity and
    /// acceleration are set to zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if a slice does not match the potential, an
    /// [`Error::Core`] workspace error if `workspace` is shorter than
    /// [`workspace_len`](Self::workspace_len), and any error of [`Newton::advance`]. After
    /// an error the step is abandoned: positions hold the last accepted Newton iterate,
    /// velocities and accelerations are unchanged.
    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments are the independent, caller-owned parts of one simulation"
    )]
    pub fn advance<P: Objective<S>>(
        &mut self,
        potential: &P,
        mass: &[S],
        load: &[S],
        constrained: DofMask<'_>,
        state: &mut State<'_, S>,
        workspace: &mut [S],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        let dim = potential.dim();

        for len in [
            mass.len(),
            load.len(),
            state.positions.len(),
            state.velocities.len(),
            state.accelerations.len(),
        ] {
            ensure_len(dim, len)?;
        }

        let (target, rest) = split_scratch(workspace, dim)?;
        let (drift, rest) = split_scratch(rest, dim)?;

        if !self.stepping {
            for index in 0..dim {
                (target[index], drift[index]) = self.predict(
                    state.positions[index],
                    state.velocities[index],
                    state.accelerations[index],
                );
            }

            self.newton.reset();
            self.stepping = true;
        }

        let coefficients = self.coefficients();
        let step = TimeStep {
            potential,
            mass,
            load,
            target,
            drift,
            inertia: coefficients.acceleration + self.damping * coefficients.velocity,
            damping: self.damping,
        };
        let outcome = self
            .newton
            .advance(&step, constrained, state.positions, rest, budget);
        let progress = outcome.inspect_err(|_| self.stepping = false)?;

        if progress.stop == StopReason::BudgetExhausted {
            return Ok(progress);
        }

        self.stepping = false;
        commit(coefficients, constrained, state, target, drift);

        Ok(progress)
    }
}

/// Updates velocities and accelerations from the solved positions.
fn commit<S: Scalar>(
    coefficients: Coefficients<S>,
    constrained: DofMask<'_>,
    state: &mut State<'_, S>,
    target: &[S],
    drift: &[S],
) {
    for (index, &position) in state.positions.iter().enumerate() {
        let correction = position - target[index];
        let free = !constrained.is_constrained(index);

        state.accelerations[index] = if free {
            coefficients.acceleration * correction
        } else {
            S::ZERO
        };
        state.velocities[index] = if free {
            drift[index] + coefficients.velocity * correction
        } else {
            S::ZERO
        };
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
