//! Tests of the explicit integrators on undamped and damped springs.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::boundary::DofMask;
use tempering_core::{Budget, StopReason};

use super::{Explicit, ExplicitScheme};
use crate::dynamics::State;
use crate::dynamics::testing::{STIFFNESS, springs};

/// Runs `steps` steps of `scheme` on unit-mass springs released from `x = 1` and returns
/// positions, velocities and the history of the total energy.
fn run(
    scheme: ExplicitScheme,
    dt: f64,
    damping: f64,
    steps: u32,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let potential = springs(2);
    let mut integrator = Explicit::new(scheme, dt, damping).unwrap();
    let (mut x, mut v, mut a) = (vec![1.0, 0.5], vec![0.0; 2], vec![0.0; 2]);
    let mut workspace = vec![0.0; Explicit::<f64>::workspace_len(&potential)];
    let mut energies = Vec::new();

    for _ in 0..steps {
        let mut state = State {
            positions: &mut x,
            velocities: &mut v,
            accelerations: &mut a,
        };
        integrator
            .advance(
                &potential,
                &[1.0; 2],
                &[0.0; 2],
                DofMask::new(&[false; 2]),
                &mut state,
                &mut workspace,
                &mut Budget::Steps(1),
            )
            .unwrap();
        energies.push(energy(&x, &v));
    }

    (x, v, energies)
}

/// The total energy of the unit-mass springs.
fn energy(x: &[f64], v: &[f64]) -> f64 {
    x.iter()
        .zip(v)
        .map(|(x, v)| 0.5 * STIFFNESS * x * x + 0.5 * v * v)
        .sum()
}

/// Returns the largest relative deviation of the energy from its initial value.
fn energy_error(energies: &[f64]) -> f64 {
    let initial = energy(&[1.0, 0.5], &[0.0; 2]);

    energies
        .iter()
        .map(|e| (e - initial).abs() / initial)
        .fold(0.0, f64::max)
}

/// Both schemes keep the energy of an undamped oscillator bounded over a thousand periods,
/// the hallmark of a symplectic integrator; Verlet keeps it much tighter.
#[test]
fn undamped_energy_stays_bounded() {
    let (_, _, euler) = run(ExplicitScheme::SymplecticEuler, 0.01, 0.0, 200_000);
    let (_, _, verlet) = run(ExplicitScheme::VelocityVerlet, 0.01, 0.0, 200_000);

    assert!(energy_error(&euler) < 0.02, "{}", energy_error(&euler));
    assert!(energy_error(&verlet) < 3e-4, "{}", energy_error(&verlet));
}

/// Halving the step reduces the Verlet error fourfold and the Euler error twofold.
#[test]
fn convergence_orders() {
    let omega = STIFFNESS.sqrt();
    let error = |scheme, steps: u32| {
        let (x, _, _) = run(scheme, 1.0 / f64::from(steps), 0.0, steps);

        (x[0] - omega.cos()).abs()
    };
    let rate = |scheme| (error(scheme, 100) / error(scheme, 200)).log2();

    assert!((1.8..2.2).contains(&rate(ExplicitScheme::VelocityVerlet)));
    assert!((0.8..1.2).contains(&rate(ExplicitScheme::SymplecticEuler)));
}

/// Damping removes energy monotonically on average and brings the springs to rest.
#[test]
fn damping_dissipates() {
    let (x, v, energies) = run(ExplicitScheme::VelocityVerlet, 0.01, 2.0, 2_000);

    assert!(energies.last().unwrap() < &1e-6);
    assert!(x.iter().chain(&v).all(|value| value.abs() < 1e-3));
}

/// A step above the stability limit `2 / omega` blows up: the documented condition.
#[test]
fn step_above_the_limit_is_unstable() {
    let (_, _, energies) = run(ExplicitScheme::VelocityVerlet, 0.7, 0.0, 200);

    assert!(*energies.last().unwrap() > 1e6);
}

/// Constrained degrees of freedom stay put; budgets count whole steps; bad input is
/// rejected.
#[test]
fn constraints_budgets_and_validation() {
    let potential = springs(2);
    let mut integrator = Explicit::new(ExplicitScheme::SymplecticEuler, 0.01, 0.0).unwrap();
    let (mut x, mut v, mut a) = (vec![1.0, 1.0], vec![0.0; 2], vec![0.0; 2]);
    let mut workspace = vec![0.0; 2];
    let mut state = State {
        positions: &mut x,
        velocities: &mut v,
        accelerations: &mut a,
    };
    let progress = integrator
        .advance(
            &potential,
            &[1.0; 2],
            &[0.0; 2],
            DofMask::new(&[true, false]),
            &mut state,
            &mut workspace,
            &mut Budget::Steps(10),
        )
        .unwrap();

    assert_eq!(progress.stop, StopReason::BudgetExhausted);
    assert_eq!(progress.spent.steps, 10);
    assert_eq!(state.positions[0], 1.0);
    assert!(state.positions[1] < 1.0);
    assert!(
        integrator
            .advance(
                &potential,
                &[0.0, 1.0],
                &[0.0; 2],
                DofMask::new(&[false; 2]),
                &mut state,
                &mut workspace,
                &mut Budget::Steps(1),
            )
            .is_err()
    );
    assert!(Explicit::new(ExplicitScheme::VelocityVerlet, 0.0, 0.0).is_err());
    assert!(Explicit::new(ExplicitScheme::VelocityVerlet, 0.1, -1.0).is_err());
}

/// Velocity Verlet saved and restored after every step follows the same trajectory, bit
/// for bit, as one that never stopped, because the primed flag travels with it; a
/// checkpoint with a negative time step is refused.
#[cfg(feature = "serde")]
#[test]
fn a_checkpointed_integrator_continues_the_trajectory() {
    let potential = springs(2);
    let (reference, _, _) = run(ExplicitScheme::VelocityVerlet, 0.05, 0.1, 40);
    let mut integrator = Explicit::new(ExplicitScheme::VelocityVerlet, 0.05, 0.1).unwrap();
    let (mut x, mut v, mut a) = (vec![1.0, 0.5], vec![0.0; 2], vec![0.0; 2]);
    let mut workspace = vec![0.0; Explicit::<f64>::workspace_len(&potential)];

    for _ in 0..40 {
        let mut state = State {
            positions: &mut x,
            velocities: &mut v,
            accelerations: &mut a,
        };
        integrator
            .advance(
                &potential,
                &[1.0; 2],
                &[0.0; 2],
                DofMask::new(&[false; 2]),
                &mut state,
                &mut workspace,
                &mut Budget::Steps(1),
            )
            .unwrap();

        let mut bytes = [0_u8; 64];
        let checkpoint = postcard::to_slice(&integrator, &mut bytes).expect("it fits");
        integrator = postcard::from_bytes(checkpoint).expect("a checkpoint reads back");
    }

    assert_eq!(x, reference);

    let mut invalid = integrator;
    invalid.dt = -1.0;
    let mut bytes = [0_u8; 64];
    let checkpoint = postcard::to_slice(&invalid, &mut bytes).unwrap();

    assert!(postcard::from_bytes::<Explicit<f64>>(checkpoint).is_err());
}
