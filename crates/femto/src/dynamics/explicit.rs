//! Explicit symplectic time integration: one force evaluation per step, no solve.

use crate::boundary::DofMask;
use crate::operator::{ResidualOperator, split_scratch};
use crate::{Error, Scalar, ensure_len};
use tempering_core::{Budget, Progress, StopReason, Work};

use crate::dynamics::State;

/// What one explicit step costs: one step and one force evaluation.
const STEP_COST: Work = Work::new(1, 1, 1);

/// What computing the initial accelerations of [`ExplicitScheme::VelocityVerlet`] costs.
const PRIMING_COST: Work = Work::new(0, 1, 1);

/// The explicit scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExplicitScheme {
    /// Semi-implicit (symplectic) Euler: the velocity is updated from the current force,
    /// then the position from the new velocity. First order, but symplectic, so the energy
    /// of an undamped system oscillates around its true value instead of drifting.
    SymplecticEuler,
    /// Velocity Verlet (Störmer–Verlet): half a velocity kick, a full drift, the new force,
    /// the second half kick. Second order and symplectic, at the same single force
    /// evaluation per step; it keeps the accelerations in [`State::accelerations`].
    VelocityVerlet,
}

/// An explicit integrator for a body with lumped masses.
///
/// Explicit schemes cost one evaluation of the internal forces per step, with no linear or
/// nonlinear solve, which makes them the cheapest way to advance soft bodies and cloth.
/// Their price is conditional stability: the step must stay below `2 / omega_max`, with
/// `omega_max` the highest natural frequency of the mesh, which shrinks with the element
/// size and grows with the stiffness. Stiff or finely meshed bodies need the implicit
/// [`Integrator`](crate::dynamics::Integrator) instead.
///
/// The force on the body is `load - grad E(x) - damping * M v`, with `E` the stored energy
/// of `potential` and mass-proportional `damping`. Degrees of freedom flagged in the
/// constraint mask keep their position; their velocity and acceleration are set to zero.
///
/// # Budget
///
/// [`advance`](Self::advance) runs whole steps until the budget is spent, so
/// `Budget::Steps(n)` advances exactly `n` steps. A step is never split.
///
/// # Examples
///
/// ```
/// use femto::boundary::DofMask;
/// use femto::dynamics::{Explicit, ExplicitScheme, State};
/// # use femto::operator::ResidualOperator;
/// # struct Spring;
/// # impl ResidualOperator<f64> for Spring {
/// #     fn dim(&self) -> usize { 1 }
/// #     fn residual(&self, x: &[f64], out: &mut [f64], _: &mut [f64]) -> Result<(), femto::Error> {
/// #         out[0] = 4.0 * x[0];
/// #         Ok(())
/// #     }
/// # }
/// use tempering_core::Budget;
///
/// // A unit mass on a spring of stiffness 4: period pi.
/// let mut integrator = Explicit::new(ExplicitScheme::VelocityVerlet, 1e-3, 0.0)?;
/// let (mut x, mut v, mut a) = ([1.0], [0.0], [0.0]);
/// let mut state = State { positions: &mut x, velocities: &mut v, accelerations: &mut a };
/// let mut workspace = [0.0; 1];
///
/// integrator.advance(&Spring, &[1.0], &[0.0], DofMask::new(&[false]), &mut state,
///     &mut workspace, &mut Budget::Steps(3142))?;
///
/// assert!((state.positions[0] - 1.0).abs() < 1e-3);
/// # Ok::<(), femto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "persist::ExplicitParts<S>",
        bound(deserialize = "S: Scalar + serde::Deserialize<'de>")
    )
)]
pub struct Explicit<S> {
    /// The scheme.
    scheme: ExplicitScheme,
    /// The time step.
    dt: S,
    /// Mass-proportional damping coefficient, per unit time.
    damping: S,
    /// `true` once [`State::accelerations`] holds the accelerations of the current state,
    /// as velocity Verlet needs.
    primed: bool,
}

/// The parts of one simulation that stay fixed across steps.
#[derive(Debug, Clone, Copy)]
struct Body<'a, S, P> {
    /// The stored energy; its residual is the internal force.
    potential: &'a P,
    /// Lumped mass of every degree of freedom. All positive.
    mass: &'a [S],
    /// External force on every degree of freedom.
    load: &'a [S],
    /// The degrees of freedom held in place.
    constrained: DofMask<'a>,
}

impl<S: Scalar> Explicit<S> {
    /// Creates an integrator with time step `dt` and mass-proportional `damping`.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::InvalidParameter`], wrapped in [`Error::Core`], if `dt`
    /// is not positive and finite or `damping` is negative or not finite.
    pub fn new(scheme: ExplicitScheme, dt: S, damping: S) -> Result<Self, Error> {
        let valid = dt > S::ZERO && dt.is_finite() && damping >= S::ZERO && damping.is_finite();

        if !valid {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self {
            scheme,
            dt,
            damping,
            primed: false,
        })
    }

    /// The time step.
    #[must_use]
    pub const fn dt(&self) -> S {
        self.dt
    }

    /// Returns the workspace length [`advance`](Self::advance) needs: one vector plus the
    /// potential's scratch.
    #[must_use]
    pub fn workspace_len<P: ResidualOperator<S>>(potential: &P) -> usize {
        potential.dim() + potential.scratch_len()
    }

    /// Declares that [`State::accelerations`] no longer belongs to the current state, for
    /// example after positions were moved by hand; velocity Verlet recomputes it first.
    pub const fn invalidate(&mut self) {
        self.primed = false;
    }

    /// Runs whole time steps for as long as `budget` allows.
    ///
    /// Returns [`StopReason::BudgetExhausted`] once the next step does not fit; the
    /// progress reports the work done.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if a slice does not match the potential, an
    /// [`Error::Core`] workspace error if `workspace` is shorter than
    /// [`workspace_len`](Self::workspace_len), [`tempering_core::Error::InvalidParameter`] if
    /// a mass is not positive and finite, and any error of the potential. After an error
    /// the state is that of the last complete step, apart from a step whose force
    /// evaluation failed half way, which may have moved the positions.
    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments are the independent, caller-owned parts of one simulation"
    )]
    pub fn advance<P: ResidualOperator<S>>(
        &mut self,
        potential: &P,
        mass: &[S],
        load: &[S],
        constrained: DofMask<'_>,
        state: &mut State<'_, S>,
        workspace: &mut [S],
        budget: &mut Budget,
    ) -> Result<Progress, Error> {
        check_shapes(potential, mass, load, constrained, state)?;

        let body = Body {
            potential,
            mass,
            load,
            constrained,
        };
        let (force, scratch) = split_scratch(workspace, potential.dim())?;
        let mut spent = Work::ZERO;

        if self.scheme == ExplicitScheme::VelocityVerlet && !self.primed {
            if budget.charge(PRIMING_COST).is_err() {
                return Ok(Progress::new(spent, StopReason::BudgetExhausted));
            }

            spent = spent.saturating_add(PRIMING_COST);
            accelerations(
                &body,
                self.damping,
                state.positions,
                state.velocities,
                force,
                scratch,
            )?;
            state.accelerations.copy_from_slice(force);
            self.primed = true;
        }

        while budget.charge(STEP_COST).is_ok() {
            spent = spent.saturating_add(STEP_COST);

            match self.scheme {
                ExplicitScheme::SymplecticEuler => self.euler_step(&body, state, force, scratch)?,
                ExplicitScheme::VelocityVerlet => self.verlet_step(&body, state, force, scratch)?,
            }
        }

        Ok(Progress::new(spent, StopReason::BudgetExhausted))
    }

    /// One symplectic Euler step: `v += dt a(x, v)`, then `x += dt v`.
    fn euler_step<P: ResidualOperator<S>>(
        &self,
        body: &Body<'_, S, P>,
        state: &mut State<'_, S>,
        acceleration: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error> {
        accelerations(
            body,
            self.damping,
            state.positions,
            state.velocities,
            acceleration,
            scratch,
        )?;

        for ((position, velocity), &change) in state
            .positions
            .iter_mut()
            .zip(state.velocities.iter_mut())
            .zip(&*acceleration)
        {
            *velocity += self.dt * change;
            *position += self.dt * *velocity;
        }

        state.accelerations.copy_from_slice(acceleration);

        Ok(())
    }

    /// One velocity Verlet step: half kick with the stored acceleration, drift, new
    /// acceleration at the drifted state, second half kick.
    fn verlet_step<P: ResidualOperator<S>>(
        &self,
        body: &Body<'_, S, P>,
        state: &mut State<'_, S>,
        acceleration: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error> {
        let half_dt = S::from_f64(0.5) * self.dt;

        for ((position, velocity), &previous) in state
            .positions
            .iter_mut()
            .zip(state.velocities.iter_mut())
            .zip(&*state.accelerations)
        {
            *velocity += half_dt * previous;
            *position += self.dt * *velocity;
        }

        accelerations(
            body,
            self.damping,
            state.positions,
            state.velocities,
            acceleration,
            scratch,
        )?;

        for (velocity, &change) in state.velocities.iter_mut().zip(&*acceleration) {
            *velocity += half_dt * change;
        }

        state.accelerations.copy_from_slice(acceleration);

        Ok(())
    }
}

/// Writes `(load - grad E(x) - damping * m v) / m` into `out`, zero for constrained degrees
/// of freedom, whose velocities are zeroed as well.
fn accelerations<S: Scalar, P: ResidualOperator<S>>(
    body: &Body<'_, S, P>,
    damping: S,
    positions: &[S],
    velocities: &mut [S],
    out: &mut [S],
    scratch: &mut [S],
) -> Result<(), Error> {
    body.potential.residual(positions, out, scratch)?;

    for (index, entry) in out.iter_mut().enumerate() {
        if body.constrained.is_constrained(index) {
            *entry = S::ZERO;
            velocities[index] = S::ZERO;
            continue;
        }

        let mass = body.mass[index];

        *entry = (body.load[index] - *entry) / mass - damping * velocities[index];
    }

    Ok(())
}

/// Checks the lengths of all slices against the potential and the masses for positivity.
fn check_shapes<S: Scalar, P: ResidualOperator<S>>(
    potential: &P,
    mass: &[S],
    load: &[S],
    constrained: DofMask<'_>,
    state: &State<'_, S>,
) -> Result<(), Error> {
    let dim = potential.dim();

    for len in [
        mass.len(),
        load.len(),
        constrained.flags().len(),
        state.positions.len(),
        state.velocities.len(),
        state.accelerations.len(),
    ] {
        ensure_len(dim, len)?;
    }

    if !mass.iter().all(|&m| m > S::ZERO && m.is_finite()) {
        return Err(Error::Core(tempering_core::Error::InvalidParameter));
    }

    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
mod persist;
