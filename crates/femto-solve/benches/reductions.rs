//! Times the sequential and the lane-parallel inner product on vectors of solver size.
//!
//! Run with `cargo bench -p femto-solve --features simd --bench reductions`. Prints the
//! median time per call of each variant for `f32` and `f64` and their ratio.

use std::hint::black_box;
use std::time::{Duration, Instant};

use femto_core::Scalar;
use femto_solve::vector::{dot_lanes, dot_sequential};

/// Number of entries per vector: a mesh with tens of thousands of degrees of freedom.
const LENGTH: usize = 100_000;

/// Number of timed repetitions per variant; the median is reported.
const SAMPLES: usize = 51;

/// Calls per repetition, so one sample is well above the timer resolution.
const CALLS: usize = 20;

fn main() {
    report::<f32>("f32");
    report::<f64>("f64");
}

/// Times both variants for scalar type `S` and prints one line.
fn report<S: Scalar + From<i16>>(name: &str) {
    let a = values::<S>(1);
    let b = values::<S>(2);
    let sequential = median(|| dot_sequential(black_box(&a), black_box(&b)));
    let lanes = median(|| dot_lanes(black_box(&a), black_box(&b)));

    println!(
        "{name}: sequential {:>8.1} us, lanes {:>8.1} us, speed-up {:.2}x",
        micros(sequential),
        micros(lanes),
        sequential.as_secs_f64() / lanes.as_secs_f64()
    );
}

/// Returns [`LENGTH`] small values derived from `seed`.
fn values<S: Scalar + From<i16>>(seed: i16) -> Vec<S> {
    (0..LENGTH)
        .map(|index| {
            let step = i16::try_from(index % 17).expect("below 17");
            S::from(step - 8 + seed) / S::from(16)
        })
        .collect()
}

/// Returns the median duration of one call of `kernel` over [`SAMPLES`] repetitions.
fn median<S>(mut kernel: impl FnMut() -> S) -> Duration {
    let mut samples: Vec<Duration> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();

            for _ in 0..CALLS {
                black_box(kernel());
            }

            start.elapsed() / u32::try_from(CALLS).expect("few calls")
        })
        .collect();

    samples.sort_unstable();

    samples[SAMPLES / 2]
}

/// Returns `duration` in microseconds.
fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}
