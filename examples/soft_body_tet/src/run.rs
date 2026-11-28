//! Time stepping of the cantilever and what a run records.

use alloc::vec;
use alloc::vec::Vec;

use femto::Error;
use femto::boundary::DofMask;
use femto::dynamics::{Integrator, NewtonConfig, Objective, Preconditioning, Scheme, State};
use tempering_core::{Budget, StopReason};

use crate::scene::{Cantilever, FORCE_TOLERANCE, GRAVITY};

/// How a run is integrated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The time integration scheme.
    pub scheme: Scheme<f64>,
    /// The time step in seconds.
    pub dt: f64,
    /// Number of time steps.
    pub steps: usize,
    /// Mass-proportional damping in 1/s.
    pub damping: f64,
    /// Work units, sweeps over the elements, handed to the integrator per call. A game
    /// would spend one such slice per frame; `u64::MAX` finishes every step in one call.
    pub slice: u64,
    /// The preconditioner of the conjugate gradient solves inside every Newton step.
    pub preconditioning: Preconditioning,
}

impl Settings {
    /// Two seconds at 60 steps per second with implicit Euler and light damping.
    pub const FRAMES: Self = Self {
        scheme: Scheme::ImplicitEuler,
        dt: 1.0 / 60.0,
        steps: 120,
        damping: 0.5,
        slice: u64::MAX,
        preconditioning: Preconditioning::Jacobi,
    };
}

/// The state of the bar after one time step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Simulated time in seconds.
    pub time: f64,
    /// Drop of the free end in meters, see [`Cantilever::tip_deflection`].
    pub tip_deflection: f64,
    /// Stored elastic energy in joules.
    pub elastic_energy: f64,
    /// Kinetic energy in joules.
    pub kinetic_energy: f64,
    /// Smallest ratio of deformed to rest volume over all cells. Positive while no cell
    /// is inverted.
    pub min_volume_ratio: f64,
    /// Newton steps of this time step.
    pub newton_iterations: u32,
}

/// What a simulation recorded.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    /// One entry per time step.
    pub samples: Vec<Sample>,
    /// Node positions after the last step.
    pub positions: Vec<f64>,
    /// Node velocities after the last step.
    pub velocities: Vec<f64>,
    /// Sweeps over the elements spent in total.
    pub sweeps: u64,
    /// Calls of [`Integrator::advance`], one per budget slice.
    pub calls: u64,
}

impl Cantilever {
    /// Releases the bar from its undeformed shape and simulates it.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::InvalidParameter`], wrapped, for invalid settings or a
    /// zero `slice`, and any error of [`Integrator::advance`].
    pub fn simulate(&self, settings: &Settings) -> Result<Run, Error> {
        if settings.slice == 0 {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        let body = self.body();
        let newton = NewtonConfig {
            preconditioning: settings.preconditioning,
            ..NewtonConfig::new(FORCE_TOLERANCE)
        };
        let mut integrator =
            Integrator::new(settings.scheme, settings.dt, settings.damping, newton)?;
        let mut positions = self.rest_positions();
        let mut velocities = vec![0.0; self.dim()];
        let mut accelerations = self.initial_accelerations();
        let mut workspace = vec![0.0; Integrator::<f64>::workspace_len(&body)];
        let mut run = Run {
            samples: Vec::with_capacity(settings.steps),
            positions: Vec::new(),
            velocities: Vec::new(),
            sweeps: 0,
            calls: 0,
        };

        for step in 1..=settings.steps {
            loop {
                let mut budget = Budget::WorkUnits(settings.slice);
                let mut state = State {
                    positions: &mut positions,
                    velocities: &mut velocities,
                    accelerations: &mut accelerations,
                };
                let progress = integrator.advance(
                    &body,
                    &self.mass,
                    &self.load,
                    DofMask::new(&self.clamped),
                    &mut state,
                    &mut workspace,
                    &mut budget,
                )?;
                run.sweeps += progress.spent.work_units;
                run.calls += 1;

                if progress.stop != StopReason::BudgetExhausted {
                    break;
                }
            }

            let time = settings.dt * f64::from(u32::try_from(step).unwrap_or(u32::MAX));
            let iterations = integrator.newton_stats().iterations;
            run.samples
                .push(self.sample(time, iterations, &positions, &velocities)?);
        }

        run.positions = positions;
        run.velocities = velocities;

        Ok(run)
    }

    /// The accelerations at release: gravity on every free degree of freedom, because the
    /// undeformed bar exerts no elastic forces.
    fn initial_accelerations(&self) -> Vec<f64> {
        self.clamped
            .iter()
            .enumerate()
            .map(|(dof, &clamped)| if clamped { 0.0 } else { GRAVITY[dof % 3] })
            .collect()
    }

    /// Measures the state after a time step.
    fn sample(
        &self,
        time: f64,
        newton_iterations: u32,
        positions: &[f64],
        velocities: &[f64],
    ) -> Result<Sample, Error> {
        let body = self.body();
        let kinetic_energy = self
            .mass
            .iter()
            .zip(velocities)
            .map(|(mass, velocity)| 0.5 * mass * velocity * velocity)
            .sum();

        Ok(Sample {
            time,
            tip_deflection: self.tip_deflection(positions),
            elastic_energy: body.value(positions, &mut [])?,
            kinetic_energy,
            min_volume_ratio: body.min_volume_ratio(positions)?,
            newton_iterations,
        })
    }
}
