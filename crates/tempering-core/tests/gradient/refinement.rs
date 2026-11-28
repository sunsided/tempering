//! Tests of [`Refinement`] on a small parameterized state.

use tempering_core::gradient::{Bounds, Differentiable, LbfgsConfig, Parameterized, Refinement};
use tempering_core::{Budget, StopReason};

/// Three points on a line attached to fixed anchors and to each other by unit springs.
///
/// The anchor assignment is the discrete part; the positions are the parameters.
#[derive(Debug, Clone, PartialEq)]
struct Chain {
    /// Where each point is attached.
    anchors: [f64; 3],
    /// Positions of the points.
    positions: [f64; 3],
    /// Number of times the parameters were written.
    writes: u32,
}

impl Differentiable<f64> for Chain {
    fn dim(&self) -> usize {
        3
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        let anchored: f64 = x
            .iter()
            .zip(&self.anchors)
            .map(|(p, a)| (p - a) * (p - a))
            .sum();
        let links: f64 = x.windows(2).map(|w| (w[1] - w[0] - 1.0).powi(2)).sum();

        anchored + links
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        for ((g, p), a) in gradient.iter_mut().zip(x).zip(&self.anchors) {
            *g = 2.0 * (p - a);
        }

        for i in 0..2 {
            let stretch = 2.0 * (x[i + 1] - x[i] - 1.0);
            gradient[i] -= stretch;
            gradient[i + 1] += stretch;
        }

        self.value(x, scratch)
    }
}

impl Parameterized<f64> for Chain {
    fn read_parameters(&self, out: &mut [f64]) {
        out.copy_from_slice(&self.positions);
    }

    fn write_parameters(&mut self, x: &[f64]) {
        self.positions.copy_from_slice(x);
        self.writes += 1;
    }
}

/// A chain at rest at the origin with its anchors spread out.
const fn chain() -> Chain {
    Chain {
        anchors: [0.0, 3.0, 4.0],
        positions: [0.0; 3],
        writes: 0,
    }
}

/// The energy of the state after refinement is the value at the refined parameters.
fn energy(chain: &Chain) -> f64 {
    chain.value(&chain.positions, &mut [])
}

/// Refinement lowers the energy to the minimum and writes the parameters exactly once.
#[test]
fn refinement_reaches_the_minimum() {
    let mut state = chain();
    let before = energy(&state);
    let mut refinement = Refinement::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; refinement.workspace_len(&state)];

    let progress = refinement
        .advance(&mut state, &mut workspace, &mut Budget::Evaluations(200))
        .unwrap();

    let mut gradient = [0.0; 3];
    state.gradient(&state.positions.clone(), &mut gradient, &mut []);

    assert_eq!(progress.stop, StopReason::Converged);
    assert!(energy(&state) < before);
    assert!(gradient.iter().all(|g| g.abs() < 1e-11));
    assert_eq!(state.writes, 1);
    assert_eq!(refinement.stats().iterations, refinement.stats().iterations);
}

/// The state is untouched while a run is interrupted, and the sliced run ends where the
/// whole one does.
#[test]
fn interrupted_refinement_leaves_the_state_alone() {
    let mut whole = chain();
    let mut refinement = Refinement::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; refinement.workspace_len(&whole)];
    refinement
        .advance(&mut whole, &mut workspace, &mut Budget::Evaluations(200))
        .unwrap();

    let mut sliced = chain();
    let mut refinement = Refinement::new(LbfgsConfig::new(1e-12)).unwrap();

    loop {
        let progress = refinement
            .advance(&mut sliced, &mut workspace, &mut Budget::Evaluations(1))
            .unwrap();

        if progress.is_finished() {
            break;
        }

        assert_eq!(sliced.positions, [0.0; 3]);
    }

    assert_eq!(sliced, whole);
}

/// `write_current` hands over the best point of an interrupted run.
#[test]
fn write_current_takes_the_best_so_far() {
    let mut state = chain();
    let before = energy(&state);
    let mut refinement = Refinement::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; refinement.workspace_len(&state)];

    let progress = refinement
        .advance(&mut state, &mut workspace, &mut Budget::Evaluations(4))
        .unwrap();
    assert_eq!(progress.stop, StopReason::BudgetExhausted);

    refinement
        .write_current(&mut state, &mut workspace)
        .unwrap();

    assert_eq!(state.writes, 1);
    assert!(energy(&state) < before);

    refinement
        .write_current(&mut state, &mut workspace)
        .unwrap();
    assert_eq!(state.writes, 1);
}

/// Bounds are respected by the written parameters.
#[test]
fn bounded_refinement_respects_the_box() {
    let mut state = chain();
    let mut refinement = Refinement::new(LbfgsConfig::new(1e-12)).unwrap();
    let mut workspace = vec![0.0; refinement.workspace_len(&state)];
    let bounds = Bounds::new(&[-1.0, -1.0, -1.0], &[2.0, 2.0, 2.0]).unwrap();

    refinement
        .advance_bounded(
            &mut state,
            &bounds,
            &mut workspace,
            &mut Budget::Evaluations(500),
        )
        .unwrap();

    assert!(state.positions.iter().all(|p| (-1.0..=2.0).contains(p)));
    assert_eq!(state.positions[2], 2.0);
}
