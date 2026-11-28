//! Fuzzes the acceptance rules and the constructors that feed them.
//!
//! Energies, temperatures and proposal probabilities are arbitrary bit patterns: NaN,
//! infinities, subnormals, negative zero, `i64::MIN`. Every rule must answer with a decision
//! or an error, never a panic, and the answers must agree with what the rule promises
//! regardless of the random word: improving symmetric moves are accepted, worsening moves
//! at zero temperature are rejected, and a log-acceptance that is reported as valid is a
//! number.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use tempering::{
    Acceptance, Descent, FixedGeometric, FixedLogProbability, FixedTemperature, Geometric,
    Metropolis, Real, Schedule, StrictDescent, Threshold, accept_integer, accept_integer_hastings,
    decide, log_acceptance,
};
use tempering_fuzz::rng::Replay;

/// One fuzz case: the inputs of one acceptance decision in every energy type.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Energy change of the float rules.
    delta: f64,
    /// Temperature of the float rules.
    temperature: f64,
    /// Forward log-probability of the float rules.
    log_q_forward: f64,
    /// Reverse log-probability of the float rules.
    log_q_reverse: f64,
    /// Energy change of the integer rules.
    integer_delta: i64,
    /// Raw Q48.16 temperature of the integer rules.
    temperature_bits: u64,
    /// Raw Q15.16 forward log-probability.
    forward_bits: i32,
    /// Raw Q15.16 reverse log-probability.
    reverse_bits: i32,
    /// The words the generator hands out.
    words: Vec<u64>,
    /// Step at which the schedules are evaluated.
    step: u64,
    /// Second schedule parameter: a ratio or a last temperature.
    ratio: f64,
}

/// Checks the log-domain rule in one float type.
fn check_float<S: Real + core::fmt::Debug>(
    delta: S,
    temperature: S,
    forward: S,
    reverse: S,
    words: &[u64],
) {
    let Ok(log_alpha) = log_acceptance(delta, temperature, forward, reverse) else {
        return;
    };
    let accepted = decide(log_alpha, &mut Replay::new(words));
    let symmetric = forward == reverse;

    assert!(
        !log_alpha.is_nan(),
        "a valid log-acceptance must be a number"
    );

    if symmetric && delta <= S::ZERO {
        assert!(accepted, "improving symmetric moves are always accepted");
    }

    if symmetric && temperature == S::ZERO && delta > S::ZERO {
        assert!(!accepted, "frozen annealing rejects worsening moves");
    }

    if delta == S::INFINITY || reverse == S::NEG_INFINITY {
        assert!(
            !accepted,
            "forbidden and irreversible moves are never accepted"
        );
    }
}

/// Checks the rule objects against the free functions they wrap, on float energies.
fn check_rules(input: &Input) {
    let (delta, temperature) = (input.delta, input.temperature);
    let (forward, reverse) = (input.log_q_forward, input.log_q_reverse);
    let mut rng = Replay::new(&input.words);

    let metropolis = Metropolis.accept(delta, temperature, forward, reverse, &mut rng);
    let reference = log_acceptance(delta, temperature, forward, reverse)
        .map(|log_alpha| decide(log_alpha, &mut Replay::new(&input.words)));

    assert_eq!(metropolis, reference);

    for accepted in [
        Threshold.accept(delta, temperature, forward, reverse, &mut rng),
        Descent.accept(delta, temperature, forward, reverse, &mut rng),
        StrictDescent.accept(delta, temperature, forward, reverse, &mut rng),
    ] {
        assert_eq!(accepted.is_err(), delta.is_nan());
    }
}

/// Checks the fixed-point rules on integer energies.
fn check_integer(input: &Input) {
    let delta = input.integer_delta;
    let temperature = FixedTemperature::from_bits(input.temperature_bits);
    let forward = FixedLogProbability::from_bits(input.forward_bits);
    let reverse = FixedLogProbability::from_bits(input.reverse_bits);

    let plain = accept_integer(delta, temperature, &mut Replay::new(&input.words));
    let corrected = accept_integer_hastings(
        delta,
        temperature,
        forward,
        reverse,
        &mut Replay::new(&input.words),
    );
    let symmetric = accept_integer_hastings(
        delta,
        temperature,
        forward,
        forward,
        &mut Replay::new(&input.words),
    );

    assert_eq!(corrected.is_err(), forward.is_never());
    assert!(delta > 0 || plain);
    assert!(!(temperature.is_zero() && delta > 0 && plain));

    if !forward.is_never() {
        assert_eq!(symmetric, Ok(plain));
    }

    if reverse.is_never() {
        assert_ne!(corrected, Ok(true));
    }
}

/// Builds schedules and conversions from arbitrary floats and evaluates them anywhere.
fn check_constructors(input: &Input) {
    if let Ok(schedule) = Geometric::new(input.temperature, input.ratio) {
        let value = schedule.temperature(input.step);

        assert!(value >= 0.0 && value <= input.temperature);
    }

    if let Ok(schedule) = Geometric::between(input.temperature, input.ratio, input.step) {
        assert!(schedule.temperature(input.step) <= input.temperature);
    }

    if let Ok(schedule) = FixedGeometric::from_f64(input.temperature, input.ratio) {
        assert!(schedule.at(input.step).to_bits() <= schedule.initial().to_bits());
    }

    let initial = FixedTemperature::from_bits(input.temperature_bits);
    let last = FixedTemperature::from_bits(input.temperature_bits >> (input.step % 64));

    if let Ok(schedule) = FixedGeometric::between(initial, last, input.step) {
        check_between(&schedule, initial, last, input.step);
    }

    let _ = FixedTemperature::from_f64(input.temperature);
    let _ = FixedLogProbability::from_f64(input.log_q_forward);
}

/// Checks the promise of [`FixedGeometric::between`]: the fastest cooling that is still at
/// or above `last` after `steps`, or the slowest one there is if none gets there.
fn check_between(
    schedule: &FixedGeometric,
    initial: FixedTemperature,
    last: FixedTemperature,
    steps: u64,
) {
    let reached = schedule.at(steps).to_bits();
    let ratio = schedule.ratio_bits();

    assert!(reached <= initial.to_bits());
    assert!(reached >= last.to_bits() || ratio == u32::MAX);

    if let Ok(faster) = FixedGeometric::new(initial, ratio - 1)
        && reached >= last.to_bits()
    {
        assert!(
            faster.at(steps).to_bits() < last.to_bits(),
            "a faster ratio also reaches it"
        );
    }
}

fuzz_target!(|input: Input| {
    check_float(
        input.delta,
        input.temperature,
        input.log_q_forward,
        input.log_q_reverse,
        &input.words,
    );
    #[expect(
        clippy::cast_possible_truncation,
        reason = "any float is a valid input, rounded or not"
    )]
    check_float(
        input.delta as f32,
        input.temperature as f32,
        input.log_q_forward as f32,
        input.log_q_reverse as f32,
        &input.words,
    );
    check_rules(&input);
    check_integer(&input);
    check_constructors(&input);
});
