//! The unscented Kalman filter that tracks the two moduli, and the simulated experiment.
//!
//! The filter state is `[ln E_root, ln E_tip]`. Logarithms keep the moduli positive and
//! make the problem nearly linear, since a deflection scales like `1 / E`. The process model
//! is a random walk: the moduli are not expected to change, but are allowed to drift.
//! Measurements are the logarithms of the two deflections, so the sensor noise is relative.
//!
//! ```mermaid
//! flowchart LR
//!     T[truth: moduli, the tip one degrading] --> F1[femto solve] --> Z[noisy log deflections]
//!     P[predict: random walk] --> S[5 sigma points]
//!     S --> F2[femto solve per sigma point] --> C[correct]
//!     Z --> C --> P
//! ```

use femto_core::Error;
use minikalman::prelude::*;
use minikalman::unscented::builder::{
    KalmanFilterBuilder, KalmanFilterObservationType, KalmanFilterType,
};
use rand_core::Rng;
use temper_san::rng::Xoshiro256PlusPlus;

use crate::Cantilever;

/// Number of filter states: the logarithms of the two moduli.
const STATES: usize = 2;

/// Number of sigma points of the unscented transform, `2 * STATES + 1`.
const SIGMA: usize = 2 * STATES + 1;

/// Number of measurements: the logarithms of the two deflections.
const MEASUREMENTS: usize = 2;

/// The filter, with owned buffers.
type Filter = KalmanFilterType<STATES, SIGMA, f64>;

/// The measurement of the two deflections, with owned buffers.
type Measurement = KalmanFilterObservationType<STATES, MEASUREMENTS, SIGMA, f64>;

/// The setup of one simulated experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Experiment {
    /// Number of load cycles, one measurement each.
    pub steps: u32,
    /// Young's modulus of the root half; constant.
    pub root_modulus: f64,
    /// Young's modulus of the tip half at the first step.
    pub tip_modulus_start: f64,
    /// Young's modulus of the tip half at the last step; it degrades linearly towards it.
    pub tip_modulus_end: f64,
    /// The modulus the filter assumes for both halves before the first measurement.
    pub prior_modulus: f64,
    /// Standard deviation of the prior, in `ln E`.
    pub prior_spread: f64,
    /// Standard deviation of the drift per step the filter allows, in `ln E`.
    pub drift_per_step: f64,
    /// Relative standard deviation of the sensors, in `ln` of the deflection.
    pub sensor_noise: f64,
    /// Seed of the sensor noise.
    pub seed: u64,
}

impl Experiment {
    /// A tip half that loses 30 % of its stiffness over 200 load cycles, a prior 20 % off,
    /// and sensors with 1 % noise.
    pub const DEGRADING_TIP: Self = Self {
        steps: 200,
        root_modulus: 1000.0,
        tip_modulus_start: 1000.0,
        tip_modulus_end: 700.0,
        prior_modulus: 800.0,
        prior_spread: 0.3,
        drift_per_step: 0.006,
        sensor_noise: 0.01,
        seed: 2026,
    };

    /// Returns the true moduli at `step`, `[root, tip]`.
    #[must_use]
    pub fn truth(&self, step: u32) -> [f64; 2] {
        let progress = f64::from(step) / f64::from(self.steps.max(1));
        let tip =
            self.tip_modulus_start + (self.tip_modulus_end - self.tip_modulus_start) * progress;

        [self.root_modulus, tip]
    }
}

/// The estimate after one measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// The load cycle, from one.
    pub step: u32,
    /// The true moduli, `[root, tip]`.
    pub truth: [f64; 2],
    /// The estimated moduli, `exp` of the filter state.
    pub estimate: [f64; 2],
    /// The standard deviation of each estimate in `ln E`, which is about its relative
    /// standard deviation.
    pub spread: [f64; 2],
}

impl Sample {
    /// Returns `true` if both estimates lie within `sigmas` standard deviations of the
    /// truth.
    #[must_use]
    pub fn is_consistent(&self, sigmas: f64) -> bool {
        (0..2).all(|region| {
            (self.estimate[region].ln() - self.truth[region].ln()).abs()
                <= sigmas * self.spread[region]
        })
    }
}

/// Runs the experiment and returns the estimate after every measurement.
///
/// Every measurement costs one femto solve for the truth and one per sigma point.
///
/// # Errors
///
/// Returns any error of the finite element solves.
pub fn run(model: &Cantilever, experiment: &Experiment) -> Result<Vec<Sample>, Error> {
    let builder = KalmanFilterBuilder::<STATES, f64>::default();
    let mut filter = builder.build::<SIGMA>();
    let mut measurement = builder.observations().build::<MEASUREMENTS, SIGMA>();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(experiment.seed);
    let mut samples = Vec::with_capacity(experiment.steps as usize);

    initialize(&mut filter, &mut measurement, experiment);

    for step in 1..=experiment.steps {
        let truth = experiment.truth(step);
        let observed = measure(model, truth, experiment.sensor_noise, &mut rng)?;

        filter.predict_nonlinear(|_| {});
        measurement.measurement_vector_mut().apply(|vector| {
            vector.set_row(0, observed[0]);
            vector.set_row(1, observed[1]);
        });
        correct(&mut filter, &mut measurement, model)?;
        samples.push(sample(&filter, step, truth));
    }

    Ok(samples)
}

/// Sets the prior, the process noise and the sensor noise.
fn initialize(filter: &mut Filter, measurement: &mut Measurement, experiment: &Experiment) {
    let prior = experiment.prior_modulus.ln();

    filter.state_vector_mut().apply(|vector| {
        vector.set_row(0, prior);
        vector.set_row(1, prior);
    });
    filter
        .estimate_covariance_mut()
        .make_scalar(experiment.prior_spread * experiment.prior_spread);
    filter
        .direct_process_noise_mut()
        .make_scalar(experiment.drift_per_step * experiment.drift_per_step);
    measurement
        .measurement_noise_covariance_mut()
        .make_scalar(experiment.sensor_noise * experiment.sensor_noise);
}

/// Corrects the filter with the measurement, solving the model once per sigma point.
fn correct(
    filter: &mut Filter,
    measurement: &mut Measurement,
    model: &Cantilever,
) -> Result<(), Error> {
    let mut failure = None;

    filter.correct_sigma_point(measurement, |sigma, observed| {
        for point in 0..SIGMA {
            let moduli = [sigma[point].exp(), sigma[SIGMA + point].exp()];

            match model.deflections(moduli[0], moduli[1]) {
                Ok([mid, tip]) => {
                    observed[point] = mid.ln();
                    observed[SIGMA + point] = tip.ln();
                }
                Err(error) => failure = failure.or(Some(error)),
            }
        }
    });

    failure.map_or(Ok(()), Err)
}

/// Returns the noisy log deflections of the true structure.
fn measure(
    model: &Cantilever,
    truth: [f64; 2],
    noise: f64,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<[f64; 2], Error> {
    let [mid, tip] = model.deflections(truth[0], truth[1])?;

    Ok([
        mid.ln() + noise * standard_normal(rng),
        tip.ln() + noise * standard_normal(rng),
    ])
}

/// Reads the estimate and its spread from the filter.
fn sample(filter: &Filter, step: u32, truth: [f64; 2]) -> Sample {
    let state = filter.state_vector();
    let covariance = filter.estimate_covariance();
    let covariance = covariance.as_matrix();

    Sample {
        step,
        truth,
        estimate: [state[0].exp(), state[1].exp()],
        spread: [
            covariance.get_at(0, 0).sqrt(),
            covariance.get_at(1, 1).sqrt(),
        ],
    }
}

/// Draws a standard normal number with the Box-Muller transform.
fn standard_normal(rng: &mut Xoshiro256PlusPlus) -> f64 {
    let uniform = |rng: &mut Xoshiro256PlusPlus| {
        // 32 random bits, shifted off zero so the logarithm stays finite.
        (f64::from(u32::try_from(rng.next_u64() >> 32).expect("32 bits")) + 0.5) / 4_294_967_296.0
    };
    let (u, v) = (uniform(rng), uniform(rng));

    (-2.0 * u.ln()).sqrt() * (core::f64::consts::TAU * v).cos()
}
