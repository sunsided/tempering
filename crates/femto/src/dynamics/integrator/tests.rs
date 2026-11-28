//! Tests of the time integrators against closed-form motions and static equilibrium.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::Error;
use crate::boundary::DofMask;
use crate::material::LinearIsotropic;
use crate::mesh::MeshView;
use tempering_core::{Budget, StopReason};

use super::{Integrator, Scheme, State};
use crate::dynamics::material::StableNeoHookean;
use crate::dynamics::testing::{STIFFNESS, assert_all_close, bar, flatten, springs};
use crate::dynamics::{
    ElasticBody, Newton, NewtonConfig, Objective, StaticProblem, gravity_load, lumped_mass,
};

/// Gravity used by the tests with a body.
const GRAVITY: [f64; 3] = [0.0, -2.0, 0.0];

/// A body with masses, loads and constraints, and the motion state of a simulation of it.
struct Simulation<P> {
    /// The stored energy.
    potential: P,
    /// Lumped masses.
    mass: Vec<f64>,
    /// External forces.
    load: Vec<f64>,
    /// Constraint flags.
    fixed: Vec<bool>,
    /// Positions.
    positions: Vec<f64>,
    /// Velocities.
    velocities: Vec<f64>,
    /// Accelerations.
    accelerations: Vec<f64>,
    /// The integrator's workspace.
    workspace: Vec<f64>,
}

impl<P: Objective<f64>> Simulation<P> {
    /// Creates a simulation at rest at `positions` with unit masses, no loads and no
    /// constraints.
    fn new(potential: P, positions: Vec<f64>) -> Self {
        let dim = positions.len();
        let workspace = vec![0.0; Integrator::<f64>::workspace_len(&potential)];

        Self {
            potential,
            mass: vec![1.0; dim],
            load: vec![0.0; dim],
            fixed: vec![false; dim],
            positions,
            velocities: vec![0.0; dim],
            accelerations: vec![0.0; dim],
            workspace,
        }
    }

    /// Advances by one time step, handing the integrator `slice` work units per call.
    fn step(&mut self, integrator: &mut Integrator<f64>, slice: u64) -> StopReason {
        loop {
            let mut state = State {
                positions: &mut self.positions,
                velocities: &mut self.velocities,
                accelerations: &mut self.accelerations,
            };
            let progress = integrator
                .advance(
                    &self.potential,
                    &self.mass,
                    &self.load,
                    DofMask::new(&self.fixed),
                    &mut state,
                    &mut self.workspace,
                    &mut Budget::WorkUnits(slice),
                )
                .unwrap();

            if progress.stop != StopReason::BudgetExhausted {
                return progress.stop;
            }
        }
    }

    /// Like [`step`](Self::step), and writes the integrator to a checkpoint and reads it back
    /// after every call. The workspace and the motion state are the caller's and stay as
    /// they are.
    #[cfg(feature = "serde")]
    fn step_checkpointed(&mut self, integrator: &mut Integrator<f64>, slice: u64) -> StopReason {
        loop {
            let stop = self.step_once(integrator, slice);
            *integrator = round_trip(integrator);

            if stop != StopReason::BudgetExhausted {
                return stop;
            }
        }
    }

    /// Makes one call of [`Integrator::advance`] with `slice` work units.
    #[cfg(feature = "serde")]
    fn step_once(&mut self, integrator: &mut Integrator<f64>, slice: u64) -> StopReason {
        let mut state = State {
            positions: &mut self.positions,
            velocities: &mut self.velocities,
            accelerations: &mut self.accelerations,
        };

        integrator
            .advance(
                &self.potential,
                &self.mass,
                &self.load,
                DofMask::new(&self.fixed),
                &mut state,
                &mut self.workspace,
                &mut Budget::WorkUnits(slice),
            )
            .unwrap()
            .stop
    }

    /// Advances by `steps` time steps without a budget limit, asserting that each
    /// converges.
    fn run(&mut self, integrator: &mut Integrator<f64>, steps: usize) {
        for _ in 0..steps {
            assert_eq!(self.step(integrator, u64::MAX), StopReason::Converged);
        }
    }
}

/// Creates an integrator with a tight Newton tolerance.
fn integrator(scheme: Scheme<f64>, dt: f64, damping: f64) -> Integrator<f64> {
    Integrator::new(scheme, dt, damping, NewtonConfig::new(1e-11)).unwrap()
}

/// The material of the test bodies.
fn material() -> StableNeoHookean<f64> {
    StableNeoHookean::new(&LinearIsotropic::from_young_poisson(60.0, 0.3).unwrap()).unwrap()
}

/// Simulates the unit-mass spring with damping `damping` from `x = 1` at rest up to time
/// one and returns the error of the final position against the closed-form solution.
fn oscillator_error(scheme: Scheme<f64>, steps: u32, damping: f64) -> f64 {
    let mut simulation = Simulation::new(springs(1), vec![1.0]);
    simulation.accelerations[0] = -STIFFNESS;
    simulation.run(
        &mut integrator(scheme, 1.0 / f64::from(steps), damping),
        steps as usize,
    );

    let frequency = (STIFFNESS - 0.25 * damping * damping).sqrt();
    let exact =
        (-0.5 * damping).exp() * (frequency.cos() + 0.5 * damping / frequency * frequency.sin());

    (simulation.positions[0] - exact).abs()
}

/// Returns the mechanical energy of the unit-mass spring.
fn spring_energy(simulation: &Simulation<impl Objective<f64>>) -> f64 {
    let (x, v) = (simulation.positions[0], simulation.velocities[0]);

    0.5 * v * v + 0.5 * STIFFNESS * x * x
}

/// Builds the simulation of a bar of `cubes` unit cubes under gravity. With `clamp` the
/// nodes at `x = 0` are fixed.
fn falling_bar<'a>(
    nodes: &'a [[f64; 3]],
    cells: &'a [[u32; 4]],
    clamp: bool,
) -> Simulation<ElasticBody<'a, f64, u32, StableNeoHookean<f64>>> {
    let mesh = MeshView::new(nodes, cells).unwrap();
    let mut simulation = Simulation::new(ElasticBody::new(mesh, material()), flatten(nodes));
    lumped_mass(&mesh, 1.0, &mut simulation.mass).unwrap();
    gravity_load(&simulation.mass, GRAVITY, &mut simulation.load).unwrap();
    simulation.fixed = nodes
        .iter()
        .flat_map(|node| [clamp && node[0] == 0.0; 3])
        .collect();

    simulation
}

/// Halving the time step halves the error of implicit Euler and quarters that of the
/// trapezoidal rule, with and without damping.
#[test]
fn schemes_converge_at_their_order() {
    for damping in [0.0, 0.8] {
        let euler = oscillator_error(Scheme::ImplicitEuler, 200, damping)
            / oscillator_error(Scheme::ImplicitEuler, 400, damping);
        let trapezoidal = oscillator_error(Scheme::trapezoidal(), 50, damping)
            / oscillator_error(Scheme::trapezoidal(), 100, damping);

        assert!((1.8..2.2).contains(&euler), "implicit Euler: {euler}");
        assert!(
            (3.8..4.2).contains(&trapezoidal),
            "trapezoidal: {trapezoidal}"
        );
    }
}

/// The trapezoidal rule conserves the energy of a linear oscillator; implicit Euler and
/// physical damping only ever remove energy.
#[test]
fn energy_is_conserved_or_dissipated() {
    let cases = [
        (Scheme::trapezoidal(), 0.0, true),
        (Scheme::ImplicitEuler, 0.0, false),
        (Scheme::trapezoidal(), 0.5, false),
    ];

    for (scheme, damping, conserving) in cases {
        let mut simulation = Simulation::new(springs(1), vec![1.0]);
        simulation.accelerations[0] = -STIFFNESS;
        let mut integrator = integrator(scheme, 0.05, damping);
        let initial = spring_energy(&simulation);
        let mut previous = initial;

        for _ in 0..200 {
            simulation.run(&mut integrator, 1);
            let energy = spring_energy(&simulation);
            assert!(energy <= previous + 1e-9, "{energy} after {previous}");
            previous = energy;
        }

        assert_eq!((previous - initial).abs() < 1e-8, conserving, "{previous}");
    }
}

/// A free body in a uniform gravity field falls without deforming, and both schemes
/// reproduce their closed-form trajectories.
#[test]
fn free_fall_is_exact() {
    let (nodes, cells) = bar(1);
    let (dt, steps) = (0.1, 10_u32);
    let time = dt * f64::from(steps);

    for (scheme, drop) in [
        (Scheme::trapezoidal(), 0.5 * time * time),
        (
            Scheme::ImplicitEuler,
            0.5 * dt * dt * f64::from(steps * (steps + 1)),
        ),
    ] {
        let mut simulation = falling_bar(&nodes, &cells, false);

        for acceleration in simulation.accelerations.chunks_exact_mut(3) {
            acceleration.copy_from_slice(&GRAVITY);
        }

        simulation.run(&mut integrator(scheme, dt, 0.0), steps as usize);

        let expected: Vec<f64> = nodes
            .iter()
            .flat_map(|&[x, y, z]| [x, y + GRAVITY[1] * drop, z])
            .collect();
        assert_all_close(&simulation.positions, &expected, 1e-9);

        for velocity in simulation.velocities.chunks_exact(3) {
            assert_all_close(velocity, &[0.0, GRAVITY[1] * time, 0.0], 1e-9);
        }
    }
}

/// A damped, clamped bar settles into the static equilibrium found by Newton's method.
#[test]
fn damped_bar_settles_into_static_equilibrium() {
    let (nodes, cells) = bar(3);
    let mut simulation = falling_bar(&nodes, &cells, true);
    simulation.run(&mut integrator(Scheme::ImplicitEuler, 0.5, 2.0), 80);

    let problem = StaticProblem::new(simulation.potential, &simulation.load).unwrap();
    let mut expected = flatten(&nodes);
    let mut workspace = vec![0.0; Newton::<f64>::workspace_len(&problem)];
    let stop = Newton::new(NewtonConfig::new(1e-11))
        .unwrap()
        .advance(
            &problem,
            DofMask::new(&simulation.fixed),
            &mut expected,
            &mut workspace,
            &mut Budget::WorkUnits(u64::MAX),
        )
        .unwrap()
        .stop;

    assert_eq!(stop, StopReason::Converged);
    assert_all_close(&simulation.positions, &expected, 1e-7);
    assert_all_close(&simulation.velocities, &vec![0.0; expected.len()], 1e-7);
    assert!(expected[expected.len() - 2] < -0.05);

    for (index, &position) in simulation.positions.iter().enumerate() {
        assert!(!simulation.fixed[index] || position.to_bits() == flatten(&nodes)[index].to_bits());
    }
}

/// A trajectory does not depend on how the budget is sliced.
#[test]
fn budget_slicing_does_not_change_the_trajectory() {
    let (nodes, cells) = bar(2);
    let simulate = |slice: u64| {
        let mut simulation = falling_bar(&nodes, &cells, true);
        let mut integrator = integrator(Scheme::trapezoidal(), 0.1, 0.1);

        for _ in 0..3 {
            assert_eq!(
                simulation.step(&mut integrator, slice),
                StopReason::Converged
            );
        }

        [
            simulation.positions,
            simulation.velocities,
            simulation.accelerations,
        ]
        .concat()
    };
    let reference = simulate(u64::MAX);

    for slice in [1, 5] {
        let sliced = simulate(slice);

        assert!(
            sliced
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

/// Writes `value` with postcard into a stack buffer and reads it back.
#[cfg(feature = "serde")]
fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
    let mut buffer = [0_u8; 512];
    let bytes = postcard::to_slice(value, &mut buffer).expect("an integrator fits 512 bytes");

    postcard::from_bytes(bytes).expect("a checkpoint written here reads back")
}

/// An integrator saved and restored between every budget slice follows the same trajectory,
/// bit for bit, as one that never stopped.
#[cfg(feature = "serde")]
#[test]
fn a_checkpointed_integrator_continues_the_trajectory() {
    let (nodes, cells) = bar(2);
    let mut reference = falling_bar(&nodes, &cells, true);
    let mut restored = falling_bar(&nodes, &cells, true);
    let mut original = integrator(Scheme::trapezoidal(), 0.1, 0.1);
    let mut checkpointed = original;

    for _ in 0..3 {
        assert_eq!(reference.step(&mut original, 5), StopReason::Converged);
        assert_eq!(
            restored.step_checkpointed(&mut checkpointed, 5),
            StopReason::Converged
        );
    }

    let bits = |simulation: &Simulation<_>| -> Vec<u64> {
        [
            &simulation.positions[..],
            &simulation.velocities,
            &simulation.accelerations,
        ]
        .concat()
        .iter()
        .map(|value: &f64| value.to_bits())
        .collect()
    };

    assert_eq!(bits(&restored), bits(&reference));
    assert_eq!(checkpointed, original);
}

/// A checkpoint with a time step [`Integrator::new`] would refuse is refused.
#[cfg(feature = "serde")]
#[test]
fn a_checkpoint_with_an_invalid_time_step_is_refused() {
    let mut buffer = [0_u8; 512];
    let valid = integrator(Scheme::ImplicitEuler, 0.1, 0.0);
    let bytes = postcard::to_slice(&valid, &mut buffer).expect("fits");
    let dt = 0.1_f64.to_le_bytes();
    let offset = bytes
        .windows(dt.len())
        .position(|window| window == dt)
        .expect("postcard writes an f64 as its eight little-endian bytes");

    bytes[offset..offset + 8].copy_from_slice(&(-0.1_f64).to_le_bytes());

    assert!(postcard::from_bytes::<Integrator<f64>>(bytes).is_err());
}

/// Invalid parameters and mismatched slices are rejected.
#[test]
fn invalid_input_is_rejected() {
    let invalid = Some(Error::Core(tempering_core::Error::InvalidParameter));
    let config = NewtonConfig::new(1e-8);
    let negative_beta = Scheme::Newmark {
        beta: -0.25,
        gamma: 0.5,
    };

    assert_eq!(
        Integrator::new(Scheme::ImplicitEuler, 0.0, 0.0, config).err(),
        invalid
    );
    assert_eq!(
        Integrator::new(Scheme::ImplicitEuler, 0.1, -1.0, config).err(),
        invalid
    );
    assert_eq!(
        Integrator::new(negative_beta, 0.1, 0.0, config).err(),
        invalid
    );

    let mut simulation = Simulation::new(springs(2), vec![1.0, 2.0]);
    simulation.mass.pop();
    let mut state = State {
        positions: &mut simulation.positions,
        velocities: &mut simulation.velocities,
        accelerations: &mut simulation.accelerations,
    };
    let outcome = integrator(Scheme::ImplicitEuler, 0.1, 0.0).advance(
        &simulation.potential,
        &simulation.mass,
        &simulation.load,
        DofMask::new(&simulation.fixed),
        &mut state,
        &mut simulation.workspace,
        &mut Budget::WorkUnits(10),
    );

    assert!(matches!(outcome, Err(Error::DimensionMismatch { .. })));
}
