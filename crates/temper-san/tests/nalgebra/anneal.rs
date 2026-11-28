//! End-to-end runs through the annealer of `temper-san`.

use nalgebra::{SVector, Vector2};
use temper_core::{Budget, StopReason};
use temper_san::nalgebra::{AxisStep, BoxStep, Continuous};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Annealer, Geometric, ReversibleProblem, Symmetric};

/// The Himmelblau function: four global minima of value zero.
fn himmelblau(p: &Vector2<f64>) -> f64 {
    (p.x * p.x + p.y - 11.0).powi(2) + (p.x + p.y * p.y - 7.0).powi(2)
}

/// A separable function in eight dimensions with its minimum at `(1, 2, ..., 8) / 4`.
fn shifted_bowl(p: &SVector<f32, 8>) -> f32 {
    p.iter()
        .zip(1_u8..)
        .map(|(&x, k)| (x - f32::from(k) / 4.0).powi(2))
        .sum()
}

/// Box steps find one of the minima of the Himmelblau function, and the checkpoint holds it.
#[test]
fn box_steps_minimize_himmelblau() {
    let mut problem = Continuous::new(himmelblau, Vector2::new(0.0, 0.0));
    let mut best = Vector2::zeros();
    let schedule = Geometric::new(20.0, 0.9995).unwrap();
    let mut annealer = Annealer::with_checkpoint(schedule, &problem, &mut best)
        .unwrap()
        .with_step_limit(30_000);
    let mut proposal = Symmetric(BoxStep::new(0.2).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);

    let progress = annealer
        .advance(
            &mut problem,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();
    annealer.restore_best(&mut problem);

    assert_eq!(progress.stop, StopReason::Completed);
    assert!(annealer.state().best_energy < 1e-3);
    assert!(himmelblau(problem.position()) < 1e-3);
    assert_eq!(
        problem.energy().to_bits(),
        himmelblau(problem.position()).to_bits()
    );
}

/// Axis steps minimize a function of eight single-precision coordinates.
#[test]
fn axis_steps_minimize_in_eight_dimensions() {
    let mut problem = Continuous::new(shifted_bowl, SVector::zeros());
    let mut annealer = Annealer::new(Geometric::new(1.0_f32, 0.9998).unwrap(), &problem)
        .unwrap()
        .with_step_limit(60_000);
    let mut proposal = Symmetric(AxisStep::new(0.1_f32).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);

    annealer
        .advance(
            &mut problem,
            &mut proposal,
            &mut rng,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    assert!(annealer.state().best_energy < 1e-3);
    assert!(shifted_bowl(problem.position()) < 1e-2);
}

/// A run cut into small budgets takes the same path as one uninterrupted run.
#[test]
fn slicing_the_budget_does_not_change_the_run() {
    let run = |slice: u32| {
        let mut problem = Continuous::new(himmelblau, Vector2::new(-1.0, 1.0));
        let mut annealer = Annealer::new(Geometric::new(5.0, 0.999).unwrap(), &problem)
            .unwrap()
            .with_step_limit(5_000);
        let mut proposal = Symmetric(BoxStep::new(0.3).unwrap());
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);

        while !annealer.is_complete() {
            annealer
                .advance(
                    &mut problem,
                    &mut proposal,
                    &mut rng,
                    &mut Budget::Steps(slice),
                )
                .unwrap();
        }

        problem.into_position()
    };

    assert_eq!(run(5_000), run(37));
}

/// A position where the objective is infinite is never entered.
#[test]
fn infinite_objective_fences_the_search() {
    let fenced = |p: &Vector2<f64>| {
        if p.x < 0.0 {
            f64::INFINITY
        } else {
            (p.x - 0.05).abs() + p.y * p.y
        }
    };
    let mut problem = Continuous::new(fenced, Vector2::new(1.0, 1.0));
    let mut annealer = Annealer::new(Geometric::new(1.0, 0.999).unwrap(), &problem).unwrap();
    let mut proposal = Symmetric(BoxStep::new(0.5).unwrap());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);

    for _ in 0..5_000 {
        annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();

        assert!(problem.position().x >= 0.0);
    }
}
