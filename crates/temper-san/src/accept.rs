//! The Metropolis-Hastings acceptance rule, evaluated in the log domain.

use rand_core::Rng;

use crate::{Error, Real};

/// Returns the logarithm of the Metropolis-Hastings acceptance ratio.
///
/// For a move from `x` to `y` with energy change `delta = E(y) - E(x)` at temperature `T`:
///
/// ```text
/// ln α = -delta / T + ln q(x | y) - ln q(y | x)
/// ```
///
/// The move is accepted with probability `min(1, α)`, see [`decide`]. Staying in the log
/// domain avoids overflow of `exp(-delta / T)` for strongly improving moves and underflow
/// for strongly worsening ones.
///
/// Edge cases are defined rather than left to floating-point accidents:
///
/// - `temperature == 0` is greedy descent: the energy term is `+∞` for `delta < 0`, zero
///   for `delta == 0` and `-∞` for `delta > 0`.
/// - `delta == +∞` (a hard-forbidden state) and `log_q_reverse == -∞` (an irreversible
///   move) give `-∞`, so the move is never accepted, whatever the other terms are.
/// - An energy term that is infinite, at zero temperature or because `delta / T`
///   overflowed, decides on its own. Adding a proposal correction that overflowed the other
///   way would otherwise give NaN.
///
/// # Errors
///
/// - [`Error::NonFiniteEnergy`] if `delta` is NaN.
/// - [`Error::InvalidTemperature`] if `temperature` is NaN, negative or infinite.
/// - [`Error::InvalidProbability`] if either log-probability is NaN or `+∞`, or if
///   `log_q_forward` is `-∞`.
pub fn log_acceptance<S: Real>(
    delta: S,
    temperature: S,
    log_q_forward: S,
    log_q_reverse: S,
) -> Result<S, Error> {
    validate(delta, temperature, log_q_forward, log_q_reverse)?;

    if delta == S::INFINITY || log_q_reverse == S::NEG_INFINITY {
        return Ok(S::NEG_INFINITY);
    }

    let energy = energy_term(delta, temperature);

    if !energy.is_finite() {
        return Ok(energy);
    }

    Ok(energy + (log_q_reverse - log_q_forward))
}

/// Decides acceptance for a log acceptance ratio, drawing from `rng` only if necessary.
///
/// Returns `true` with probability `min(1, exp(log_alpha))`.
///
/// # Random number consumption
///
/// This is part of the reproducibility contract:
///
/// - `log_alpha >= 0`: accepted, nothing is drawn.
/// - `log_alpha == -∞`: rejected, nothing is drawn.
/// - otherwise: exactly one sample is drawn, see [`Real::ln_unit_sample`].
pub fn decide<S: Real, R: Rng + ?Sized>(log_alpha: S, rng: &mut R) -> bool {
    if log_alpha >= S::ZERO {
        return true;
    }

    if log_alpha == S::NEG_INFINITY {
        return false;
    }

    S::ln_unit_sample(rng) < log_alpha
}

/// Rejects inputs for which the acceptance ratio has no meaning.
fn validate<S: Real>(
    delta: S,
    temperature: S,
    log_q_forward: S,
    log_q_reverse: S,
) -> Result<(), Error> {
    if delta.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    if !temperature.is_finite() || temperature < S::ZERO {
        return Err(Error::InvalidTemperature);
    }

    if !log_q_forward.is_finite() || log_q_reverse.is_nan() || log_q_reverse == S::INFINITY {
        return Err(Error::InvalidProbability);
    }

    Ok(())
}

/// Returns `-delta / temperature`, with the zero-temperature limit taken explicitly.
///
/// At `temperature == 0` the division would produce NaN for `delta == 0`; the limit of the
/// Boltzmann factor is used instead.
fn energy_term<S: Real>(delta: S, temperature: S) -> S {
    if temperature > S::ZERO {
        return -(delta / temperature);
    }

    if delta < S::ZERO {
        S::INFINITY
    } else if delta > S::ZERO {
        S::NEG_INFINITY
    } else {
        S::ZERO
    }
}

#[cfg(test)]
mod tests {
    use core::convert::Infallible;

    use rand_core::TryRng;

    use super::{decide, log_acceptance};
    use crate::{Error, Real};

    /// A generator that returns one fixed word and counts how often it was asked.
    struct Fixed {
        /// The value returned by every draw.
        word: u64,
        /// Number of draws so far.
        draws: u32,
    }

    impl Fixed {
        /// Creates a generator that always returns `word`.
        fn new(word: u64) -> Self {
            Self { word, draws: 0 }
        }
    }

    impl TryRng for Fixed {
        type Error = Infallible;

        fn try_next_u32(&mut self) -> Result<u32, Infallible> {
            self.draws += 1;

            Ok((self.word >> 32) as u32)
        }

        fn try_next_u64(&mut self) -> Result<u64, Infallible> {
            self.draws += 1;

            Ok(self.word)
        }

        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
            dst.fill(0);

            Ok(())
        }
    }

    /// With a symmetric kernel the ratio is the plain Boltzmann exponent.
    #[test]
    fn symmetric_ratio_is_boltzmann_exponent() {
        assert_eq!(log_acceptance(3.0_f64, 2.0, 0.0, 0.0), Ok(-1.5));
        assert_eq!(log_acceptance(-3.0_f64, 2.0, 0.0, 0.0), Ok(1.5));
    }

    /// The Hastings correction adds reverse minus forward log-probability.
    #[test]
    fn hastings_ratio_shifts_the_exponent() {
        let log_alpha = log_acceptance(4.0_f64, 2.0, -1.0, -0.25).unwrap();

        assert_eq!(log_alpha.to_bits(), (-2.0_f64 + (-0.25 - -1.0)).to_bits());
    }

    /// Zero temperature turns the rule into greedy descent, including the tie.
    #[test]
    fn zero_temperature_is_greedy() {
        assert_eq!(
            log_acceptance(1.0e-9_f64, 0.0, 0.0, 0.0),
            Ok(f64::NEG_INFINITY)
        );
        assert_eq!(
            log_acceptance(-1.0e-9_f64, 0.0, 0.0, 0.0),
            Ok(f64::INFINITY)
        );
        assert_eq!(log_acceptance(0.0_f64, 0.0, 0.0, 0.0), Ok(0.0));
    }

    /// Forbidden states and irreversible moves are never accepted, even when improving.
    #[test]
    fn forbidden_and_irreversible_moves_are_never_accepted() {
        let forbidden = log_acceptance(f32::INFINITY, 1.0, 0.0, 0.0).unwrap();
        let irreversible = log_acceptance(-5.0_f32, 0.0, 0.0, f32::NEG_INFINITY).unwrap();

        assert_eq!(forbidden.to_bits(), f32::NEG_INFINITY.to_bits());
        assert_eq!(irreversible.to_bits(), f32::NEG_INFINITY.to_bits());
        assert!(!decide(forbidden, &mut Fixed::new(u64::MAX)));
    }

    /// An infinite energy term is not cancelled by a correction that overflowed the other
    /// way. Found by the `acceptance` fuzz target, which got NaN from `-∞ + ∞` here.
    #[test]
    fn overflowing_terms_do_not_cancel_to_nan() {
        let huge = f64::MAX;
        let worsening = log_acceptance(1.0e300_f64, 1.0e-300, -huge, huge).unwrap();
        let improving = log_acceptance(-1.0_f32, 0.0, f32::MAX, -f32::MAX).unwrap();
        let both_finite = log_acceptance(1.0_f64, 1.0, -huge, huge).unwrap();

        assert_eq!(worsening.to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(improving.to_bits(), f32::INFINITY.to_bits());
        assert_eq!(both_finite.to_bits(), f64::INFINITY.to_bits());
    }

    /// Every class of invalid input maps to its own error.
    #[test]
    fn invalid_inputs_are_reported() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;

        assert_eq!(
            log_acceptance(nan, 1.0, 0.0, 0.0),
            Err(Error::NonFiniteEnergy)
        );
        assert_eq!(
            log_acceptance(1.0, nan, 0.0, 0.0),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(
            log_acceptance(1.0, -1.0, 0.0, 0.0),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(
            log_acceptance(1.0, inf, 0.0, 0.0),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(
            log_acceptance(1.0, 1.0, nan, 0.0),
            Err(Error::InvalidProbability)
        );
        assert_eq!(
            log_acceptance(1.0, 1.0, -inf, 0.0),
            Err(Error::InvalidProbability)
        );
        assert_eq!(
            log_acceptance(1.0, 1.0, 0.0, nan),
            Err(Error::InvalidProbability)
        );
        assert_eq!(
            log_acceptance(1.0, 1.0, 0.0, inf),
            Err(Error::InvalidProbability)
        );
    }

    /// Certain outcomes do not consume randomness; uncertain ones consume one draw.
    #[test]
    fn decide_draws_only_when_the_outcome_is_open() {
        let mut rng = Fixed::new(0);

        assert!(decide(0.0_f64, &mut rng));
        assert!(decide(7.0_f64, &mut rng));
        assert!(!decide(f64::NEG_INFINITY, &mut rng));
        assert_eq!(rng.draws, 0);

        let _ = decide(-1.0_f64, &mut rng);
        assert_eq!(rng.draws, 1);
    }

    /// A sample near zero accepts a mildly worsening move; a sample of one rejects it.
    #[test]
    fn decide_compares_the_sample_against_the_ratio() {
        assert!(decide(-1.0_f64, &mut Fixed::new(0)));
        assert!(!decide(-1.0_f64, &mut Fixed::new(u64::MAX)));
        assert!(decide(-1.0_f32, &mut Fixed::new(0)));
        assert!(!decide(-1.0_f32, &mut Fixed::new(u64::MAX)));
    }

    /// The comparison is strict: a sample that equals the ratio rejects, and the next
    /// larger ratio accepts. Otherwise `u = 1` would accept a move of probability one half
    /// of a unit in the last place too often to notice and too rarely to test for.
    #[test]
    fn decide_rejects_a_sample_equal_to_the_ratio() {
        let word = 1_u64 << 63;
        let sample = f64::ln_unit_sample(&mut Fixed::new(word));
        let just_above = f64::from_bits(sample.to_bits() - 1);

        assert!(sample < 0.0 && just_above > sample);
        assert!(!decide(sample, &mut Fixed::new(word)));
        assert!(decide(just_above, &mut Fixed::new(word)));
    }
}
