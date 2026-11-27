//! Properties of the simulated motion.

use femto::dynamics::Scheme;
use femto::operator::ResidualOperator;
use soft_body_tet::Settings;

use crate::bar;

/// Returns the tip deflection after half a second, simulated with `steps` time steps.
fn tip_after_half_a_second(scheme: Scheme<f64>, steps: u32) -> f64 {
    let settings = Settings {
        scheme,
        dt: 0.5 / f64::from(steps),
        steps: steps as usize,
        ..Settings::FRAMES
    };

    bar(1).simulate(&settings).unwrap().samples[steps as usize - 1].tip_deflection
}

/// In the documented scenario no cell inverts, all energies stay finite and every time
/// step converges in a few Newton steps.
#[test]
fn documented_scenario_stays_well_behaved() {
    let run = bar(1).simulate(&Settings::FRAMES).unwrap();
    let deepest = run
        .samples
        .iter()
        .fold(0.0_f64, |max, sample| max.max(sample.tip_deflection));

    assert_eq!(run.samples.len(), 120);
    assert!(deepest > 0.25 && deepest < 0.6, "{deepest}");

    for sample in &run.samples {
        assert!(sample.min_volume_ratio > 0.8, "{sample:?}");
        assert!(sample.elastic_energy.is_finite() && sample.elastic_energy >= 0.0);
        assert!(sample.kinetic_energy.is_finite());
        assert!((1..=6).contains(&sample.newton_iterations), "{sample:?}");
    }
}

/// Internal forces of the moving bar have no resultant.
#[test]
fn internal_forces_balance_in_motion() {
    let bar = bar(1);
    let settings = Settings {
        steps: 25,
        ..Settings::FRAMES
    };
    let run = bar.simulate(&settings).unwrap();
    let mut force = vec![0.0; bar.dim()];
    bar.body()
        .residual(&run.positions, &mut force, &mut [])
        .unwrap();
    let largest = force
        .iter()
        .fold(0.0_f64, |max, entry| max.max(entry.abs()));

    assert!(largest > 1.0);

    for axis in 0..3 {
        let resultant: f64 = force.iter().skip(axis).step_by(3).sum();
        assert!(resultant.abs() < 1e-10 * largest, "{resultant}");
    }
}

/// Halving the time step moves the trajectory less each time, and both schemes approach
/// the same motion.
#[test]
fn trajectory_converges_under_time_step_refinement() {
    let euler: Vec<f64> = [15, 30, 60, 120]
        .map(|steps| tip_after_half_a_second(Scheme::ImplicitEuler, steps))
        .to_vec();
    let changes: Vec<f64> = euler
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .collect();
    let trapezoidal = [60, 120].map(|steps| tip_after_half_a_second(Scheme::trapezoidal(), steps));

    assert!(changes[1] < 0.7 * changes[0], "{changes:?}");
    assert!(changes[2] < 0.7 * changes[1], "{changes:?}");
    assert!((trapezoidal[1] - trapezoidal[0]).abs() < changes[2]);
    assert!((trapezoidal[1] - euler[3]).abs() < 2.0 * changes[2]);
}

/// With strong damping the bar comes to rest in its static equilibrium.
#[test]
fn damped_motion_settles_at_the_equilibrium() {
    let bar = bar(1);
    let settings = Settings {
        dt: 1.0 / 30.0,
        steps: 150,
        damping: 8.0,
        ..Settings::FRAMES
    };
    let run = bar.simulate(&settings).unwrap();
    let last = run.samples[149];
    let expected = bar.tip_deflection(&bar.equilibrium().unwrap());

    assert!((last.tip_deflection - expected).abs() < 1e-4, "{last:?}");
    assert!(last.kinetic_energy < 1e-6);
}

/// Spreading every time step over small budget slices, as a frame loop would, changes
/// neither the motion nor the work.
#[test]
fn frame_budget_does_not_change_the_motion() {
    let bar = bar(1);
    let settings = Settings {
        steps: 20,
        ..Settings::FRAMES
    };
    let whole = bar.simulate(&settings).unwrap();
    let sliced = bar
        .simulate(&Settings {
            slice: 25,
            ..settings
        })
        .unwrap();

    assert_eq!(whole.calls, 20);
    assert!(sliced.calls > 40);
    assert_eq!(sliced.sweeps, whole.sweeps);
    assert_eq!(sliced.samples, whole.samples);
    assert!(
        sliced
            .positions
            .iter()
            .zip(&whole.positions)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}
