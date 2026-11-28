//! Tests of the XPBD solver against physical predictions and the budget contract.

extern crate std;

use std::vec;
use std::vec::Vec;

use tempering_core::Budget;

use super::{Xpbd, XpbdConfig};
use crate::xpbd::{ConstraintSet, Distance, Group, Particles, Plane, Vec3, Volume};

/// Frame length of every test, in seconds.
const DT: f64 = 1.0 / 60.0;

/// Owned particle state, so a test can borrow it as [`Particles`] when stepping.
struct State {
    /// Positions.
    positions: Vec<Vec3<f64>>,
    /// Solver scratch.
    previous: Vec<Vec3<f64>>,
    /// Velocities.
    velocities: Vec<Vec3<f64>>,
    /// Inverse masses.
    inverse_masses: Vec<f64>,
}

impl State {
    /// Particles at rest at `positions`.
    fn new(positions: Vec<Vec3<f64>>, inverse_masses: Vec<f64>) -> Self {
        let count = positions.len();

        Self {
            positions,
            previous: vec![[0.0; 3]; count],
            velocities: vec![[0.0; 3]; count],
            inverse_masses,
        }
    }

    /// Borrows the state as particles.
    fn particles(&mut self) -> Particles<'_, f64> {
        Particles::new(
            &mut self.positions,
            &mut self.previous,
            &mut self.velocities,
            &self.inverse_masses,
        )
        .unwrap()
    }

    /// Runs `frames` frames with an unlimited budget.
    fn run<C: ConstraintSet<f64>>(
        &mut self,
        solver: &Xpbd<f64>,
        constraints: &mut C,
        planes: &[Plane<f64>],
        frames: usize,
    ) {
        for _ in 0..frames {
            solver
                .step(
                    &mut self.particles(),
                    constraints,
                    planes,
                    DT,
                    &mut Budget::Steps(u32::MAX),
                )
                .unwrap();
        }
    }
}

/// A solver with `substeps` substeps and damping `damping`.
fn solver(substeps: u32, damping: f64) -> Xpbd<f64> {
    Xpbd::new(XpbdConfig {
        substeps,
        damping,
        ..XpbdConfig::new()
    })
    .unwrap()
}

/// Extension of a 2 kg mass hanging from a spring of compliance `1e-3` m/N, after the
/// motion has been damped out.
fn hanging_extension(substeps: u32) -> f64 {
    let mut state = State::new(vec![[0.0; 3], [0.0, -1.0, 0.0]], vec![0.0, 0.5]);
    let spring = [Distance::new(0, 1, 1.0, 1e-3)];
    let mut lambdas = [0.0];
    let mut group = Group::new(&spring, &mut lambdas).unwrap();

    state.run(&solver(substeps, 4.0), &mut group, &[], 600);

    -state.positions[1][1] - 1.0
}

/// A compliant spring stretches by `m g alpha`, the static deflection of a spring of
/// stiffness `1 / alpha`.
#[test]
fn compliance_is_inverse_stiffness() {
    let expected = 2.0 * 9.81 * 1e-3;
    let extension = hanging_extension(10);

    assert!(
        (extension - expected).abs() < 1e-4 * expected,
        "{extension} vs {expected}"
    );
}

/// The static deflection does not depend on the substep count: the stiffness is a
/// material property, not an artefact of the iteration.
#[test]
fn stiffness_does_not_depend_on_substeps() {
    let coarse = hanging_extension(2);
    let fine = hanging_extension(40);

    assert!((coarse - fine).abs() < 1e-4 * fine, "{coarse} vs {fine}");
}

/// A horizontal rope of rigid links, pinned at one end.
fn rope(links: usize) -> (State, Vec<Distance<f64>>) {
    let positions: Vec<Vec3<f64>> = (0..=links)
        .map(|i| [0.1 * f64::from(u32::try_from(i).unwrap()), 0.0, 0.0])
        .collect();
    let mut inverse_masses = vec![10.0; links + 1];
    inverse_masses[0] = 0.0;
    let segments = (0..links)
        .map(|i| Distance::at_rest(&positions, i, i + 1, 0.0))
        .collect();

    (State::new(positions, inverse_masses), segments)
}

/// A falling rigid rope keeps its segment lengths and does not gain energy.
#[test]
fn rope_keeps_its_length_and_loses_energy() {
    let (mut state, segments) = rope(20);
    let mut lambdas = vec![0.0; segments.len()];
    let mut group = Group::new(&segments, &mut lambdas).unwrap();
    let gravity = XpbdConfig::<f64>::new().gravity;
    let start = state.particles().gravity_energy(gravity);

    state.run(&solver(20, 0.0), &mut group, &[], 120);

    let particles = state.particles();
    let energy = particles.kinetic_energy() + particles.gravity_energy(gravity);
    let worst = segments
        .iter()
        .map(|s| {
            let d = crate::xpbd::vector::sub(
                state.positions[s.particles[1]],
                state.positions[s.particles[0]],
            );
            (crate::xpbd::vector::norm(d) - s.rest).abs() / s.rest
        })
        .fold(0.0, f64::max);

    assert!(worst < 0.01, "worst relative stretch {worst}");
    assert!(energy <= start + 1e-9, "{energy} > {start}");
    assert!(state.positions[20][1] < -1.0, "the rope fell");
}

/// The corners and eight nodes of a unit cube split into five tetrahedra.
fn cube(height: f64) -> (Vec<Vec3<f64>>, [[usize; 4]; 5]) {
    let positions = (0..8)
        .map(|k| {
            let bit = |b: usize| f64::from(u8::from(k & b != 0));
            [bit(1), height + bit(2), bit(4)]
        })
        .collect();
    let tets = [
        [0, 1, 2, 4],
        [1, 3, 2, 7],
        [1, 4, 5, 7],
        [2, 7, 6, 4],
        [1, 2, 4, 7],
    ];

    (positions, tets)
}

/// A soft cube dropped on the ground comes to rest on it with its volume intact.
#[test]
fn soft_cube_lands_and_keeps_its_volume() {
    let (positions, tets) = cube(1.0);
    let mut edges = Vec::new();

    for tet in &tets {
        for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            edges.push(Distance::at_rest(&positions, tet[a], tet[b], 1e-4));
        }
    }

    let volumes: Vec<Volume<f64>> = tets
        .iter()
        .map(|&t| Volume::at_rest(&positions, t, 0.0))
        .collect();
    let rest: f64 = volumes.iter().map(|v| v.rest).sum();
    let mut state = State::new(positions, vec![1.0; 8]);
    let (mut l1, mut l2) = (vec![0.0; edges.len()], vec![0.0; volumes.len()]);
    let mut set = (
        Group::new(&edges, &mut l1).unwrap(),
        Group::new(&volumes, &mut l2).unwrap(),
    );

    state.run(&solver(10, 1.0), &mut set, &[Plane::ground(0.0, 0.5)], 300);

    let now: f64 = volumes
        .iter()
        .map(|v| {
            v.rest
                + crate::xpbd::Constraint::evaluate(v, &v.particles.map(|i| state.positions[i]))
                    .unwrap()
                    .0
        })
        .sum();
    let lowest = state
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let speed = state
        .velocities
        .iter()
        .map(|v| crate::xpbd::vector::norm(*v))
        .fold(0.0, f64::max);

    assert!(lowest > -1e-9 && lowest < 0.01, "lowest point {lowest}");
    assert!((now - rest).abs() < 1e-3 * rest, "{now} vs {rest}");
    assert!(speed < 0.05, "still moving at {speed}");
}

/// A tight budget takes fewer substeps but still advances the frame; none at all leaves
/// the state unchanged.
#[test]
fn budget_degrades_gracefully() {
    let (mut state, segments) = rope(4);
    let mut lambdas = vec![0.0; segments.len()];
    let mut group = Group::new(&segments, &mut lambdas).unwrap();
    let xpbd = solver(10, 0.0);

    let mut tight = Budget::Steps(3);
    let report = xpbd
        .step(&mut state.particles(), &mut group, &[], DT, &mut tight)
        .unwrap();
    assert_eq!(report.substeps, 3);
    assert_eq!(tight, Budget::Steps(0));
    assert!(state.positions[4][1] < 0.0);

    let before = state.positions.clone();
    let report = xpbd
        .step(&mut state.particles(), &mut group, &[], DT, &mut tight)
        .unwrap();
    assert!(!report.advanced());
    assert_eq!(state.positions, before);

    let cost = xpbd.substep_cost(5, 4, 0);
    let mut units = Budget::WorkUnits(cost.work_units * 7 + 1);
    let report = xpbd
        .step(&mut state.particles(), &mut group, &[], DT, &mut units)
        .unwrap();
    assert_eq!(report.substeps, 7);
    assert_eq!(units, Budget::WorkUnits(1));
}

/// The same inputs give bit-identical trajectories.
#[test]
fn deterministic() {
    let trajectory = || {
        let (mut state, segments) = rope(8);
        let mut lambdas = vec![0.0; segments.len()];
        let mut group = Group::new(&segments, &mut lambdas).unwrap();
        state.run(&solver(5, 0.5), &mut group, &[Plane::ground(-0.5, 0.3)], 90);
        state.positions
    };

    assert_eq!(trajectory(), trajectory());
}

/// Invalid configurations, time steps, planes and constraint indices are reported.
#[test]
fn invalid_input_is_reported() {
    assert!(
        Xpbd::new(XpbdConfig {
            substeps: 0,
            ..XpbdConfig::<f64>::new()
        })
        .is_err()
    );
    assert!(
        Xpbd::new(XpbdConfig {
            damping: -1.0,
            ..XpbdConfig::<f64>::new()
        })
        .is_err()
    );

    let (mut state, segments) = rope(2);
    let mut lambdas = vec![0.0; segments.len()];
    let mut group = Group::new(&segments, &mut lambdas).unwrap();
    let xpbd = solver(4, 0.0);
    let mut budget = Budget::Steps(100);
    let tilted = Plane {
        normal: [0.0, 2.0, 0.0],
        offset: 0.0,
        friction: 0.0,
    };

    assert!(
        xpbd.step(&mut state.particles(), &mut group, &[], 0.0, &mut budget)
            .is_err()
    );
    assert!(
        xpbd.step(
            &mut state.particles(),
            &mut group,
            &[tilted],
            DT,
            &mut budget
        )
        .is_err()
    );

    let far = [Distance::new(0, 9, 1.0, 0.0)];
    let mut one = [0.0];
    let mut broken = Group::new(&far, &mut one).unwrap();
    assert_eq!(
        xpbd.step(&mut state.particles(), &mut broken, &[], DT, &mut budget),
        Err(crate::Error::InvalidStructure)
    );
    assert_eq!(budget, Budget::Steps(100));
}

/// Horizontal speed of a free particle that starts at 1 m/s, after one second with
/// damping rate one per second and `substeps` substeps per frame.
fn damped_speed(substeps: u32) -> f64 {
    let mut state = State::new(vec![[0.0; 3]], vec![1.0]);
    let none: [Distance<f64>; 0] = [];
    let mut lambdas: [f64; 0] = [];
    let mut group = Group::new(&none, &mut lambdas).unwrap();

    state.velocities[0] = [1.0, 0.0, 0.0];
    state.run(&solver(substeps, 1.0), &mut group, &[], 60);

    state.velocities[0][0]
}

/// Damping per substep composes to `exp(-damping * t)` whatever the substep count.
#[test]
fn damping_does_not_depend_on_substeps() {
    let expected = (-1.0_f64).exp();

    for substeps in [1, 10, 40] {
        let speed = damped_speed(substeps);

        assert!(
            (speed - expected).abs() < 1e-2 * expected,
            "{substeps}: {speed}"
        );
    }
}

/// Damping that would reverse the velocity of one long substep stops the particle
/// instead of failing the step, so a tight budget does not turn valid settings into an
/// error.
#[test]
fn strong_damping_survives_a_tight_budget() {
    let mut state = State::new(vec![[0.0; 3]], vec![1.0]);
    let none: [Distance<f64>; 0] = [];
    let mut lambdas: [f64; 0] = [];
    let mut group = Group::new(&none, &mut lambdas).unwrap();
    let xpbd = solver(10, 300.0);
    let mut budget = Budget::Steps(1);

    state.velocities[0] = [1.0, 0.0, 0.0];
    let report = xpbd
        .step(&mut state.particles(), &mut group, &[], DT, &mut budget)
        .unwrap();

    assert_eq!(report.substeps, 1);
    assert_eq!(state.velocities[0], [0.0; 3]);
}
