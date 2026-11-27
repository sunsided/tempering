//! The replica-exchange acceptance rule, in floating point and in fixed point.

use rand_core::Rng;

use crate::integer::neg_ln_unit_sample;
use crate::{Error, FixedTemperature, Real, decide};

/// Returns the logarithm of the acceptance ratio for exchanging two replicas.
///
/// For replicas `a` and `b` with energies `E_a`, `E_b` at temperatures `T_a`, `T_b`, and
/// `difference = E_a - E_b`:
///
/// ```text
/// ln α = (1 / T_a - 1 / T_b) · (E_a - E_b)
/// ```
///
/// The exchange is accepted with probability `min(1, α)`, see [`decide`]. This is the ratio
/// that keeps the joint Boltzmann distribution of all replicas invariant: the colder
/// replica always takes the lower energy when offered, and gives it up only with the
/// probability that makes the exchange reversible.
///
/// A temperature of zero is the limit of an infinitely cold replica: it takes any lower
/// energy and never gives one up. Equal temperatures, or equal energies, give zero.
///
/// # Errors
///
/// - [`Error::NonFiniteEnergy`] if `difference` is NaN.
/// - [`Error::InvalidTemperature`] if a temperature is NaN, negative or infinite.
///
/// # Examples
///
/// ```
/// use temper_san::log_swap_acceptance;
///
/// // The cold replica (T = 1) sits 3 above the hot one (T = 2): exchanging is certain.
/// assert_eq!(log_swap_acceptance(3.0_f64, 1.0, 2.0), Ok(1.5));
///
/// // The other way round the exchange is accepted with probability exp(-1.5).
/// assert_eq!(log_swap_acceptance(-3.0_f64, 1.0, 2.0), Ok(-1.5));
/// ```
pub fn log_swap_acceptance<S: Real>(
    difference: S,
    temperature_a: S,
    temperature_b: S,
) -> Result<S, Error> {
    if difference.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    for temperature in [temperature_a, temperature_b] {
        if !temperature.is_finite() || temperature < S::ZERO {
            return Err(Error::InvalidTemperature);
        }
    }

    if temperature_a == temperature_b || difference == S::ZERO {
        return Ok(S::ZERO);
    }

    // At least one inverse is finite here, so the difference is never NaN, and the product
    // is never zero times infinity because `difference` is not zero.
    let inverse_difference = S::ONE / temperature_a - S::ONE / temperature_b;

    Ok(inverse_difference * difference)
}

/// Decides a replica exchange for floating-point energies.
///
/// Draws from `rng` as documented at [`decide`]: nothing if the exchange is certain or
/// impossible, one sample otherwise.
///
/// # Errors
///
/// Reports what [`log_swap_acceptance`] reports.
pub(crate) fn accept_swap_real<S: Real, R: Rng + ?Sized>(
    difference: S,
    temperature_a: S,
    temperature_b: S,
    rng: &mut R,
) -> Result<bool, Error> {
    let log_alpha = log_swap_acceptance(difference, temperature_a, temperature_b)?;

    Ok(decide(log_alpha, rng))
}

/// Decides a replica exchange for integer energies, with integer operations only.
///
/// `difference` is `E_a - E_b`. The exchange is accepted with probability
/// `min(1, exp((1 / T_a - 1 / T_b) · difference))`. Writing `cold` and `hot` for the lower
/// and the higher temperature and `d` for the energy of the colder replica minus that of
/// the hotter one, the exchange is certain for `d >= 0`. Otherwise, with `u` uniform in
/// `(0, 1]`, it is accepted if
///
/// ```text
/// ln u < d · (hot - cold) / (cold · hot)   ⇔   -ln u · cold · hot > |d| · (hot - cold)
/// ```
///
/// The right-hand form has no division. Both sides are computed exactly in 128 bits; if the
/// left side does not fit, it exceeds anything the right side can be. The sampled `-ln u`
/// carries the approximation described at [`accept_integer`](crate::accept_integer).
///
/// # Random number consumption
///
/// - equal temperatures, `d >= 0`, or a colder temperature of zero: decided, nothing is
///   drawn.
/// - otherwise: exactly one `next_u32` is drawn.
///
/// # Examples
///
/// ```
/// use temper_san::rng::Xoshiro128PlusPlus;
/// use temper_san::{FixedTemperature, accept_swap_integer};
///
/// let mut rng = Xoshiro128PlusPlus::seed_from_u64(1);
/// let cold = FixedTemperature::from_integer(1);
/// let hot = FixedTemperature::from_integer(8);
///
/// // The cold replica is worse by 5: it always takes the better state.
/// assert!(accept_swap_integer(5, cold, hot, &mut rng));
///
/// // A frozen replica never gives up a better state.
/// assert!(!accept_swap_integer(-1, FixedTemperature::ZERO, hot, &mut rng));
/// ```
pub fn accept_swap_integer<R: Rng + ?Sized>(
    difference: i64,
    temperature_a: FixedTemperature,
    temperature_b: FixedTemperature,
    rng: &mut R,
) -> bool {
    if temperature_a == temperature_b {
        return true;
    }

    let a_is_colder = temperature_a < temperature_b;
    let (cold, hot) = if a_is_colder {
        (temperature_a, temperature_b)
    } else {
        (temperature_b, temperature_a)
    };

    // The colder replica holding the higher energy, or a tie, makes the exchange certain.
    if difference == 0 || (difference > 0) == a_is_colder {
        return true;
    }

    if cold.is_zero() {
        return false;
    }

    let sample = neg_ln_unit_sample(rng);

    sample_outweighs(sample, cold, hot, difference.unsigned_abs())
}

/// Returns `true` if `sample · cold · hot > loss · (hot - cold)`, with `sample` in units of
/// `2^-16` and `hot` above `cold`.
///
/// The left side carries 48 fractional bits and the right side 16, so the left side is
/// compared after dropping 32 bits, with the dropped bits breaking a tie.
fn sample_outweighs(sample: u32, cold: FixedTemperature, hot: FixedTemperature, loss: u64) -> bool {
    let spread = hot.to_bits() - cold.to_bits();
    let demand = u128::from(loss) * u128::from(spread);
    let product = u128::from(cold.to_bits()) * u128::from(hot.to_bits());

    let Some(supply) = product.checked_mul(u128::from(sample)) else {
        // The demand is below 2^128, so an overflowing supply exceeds it.
        return true;
    };

    let whole = supply >> 32;
    let has_fraction = supply & 0xFFFF_FFFF != 0;

    whole > demand || (whole == demand && has_fraction)
}

#[cfg(test)]
mod tests {
    use super::{accept_swap_integer, accept_swap_real, log_swap_acceptance, sample_outweighs};
    use crate::integer::tests::Fixed;
    use crate::{Error, FixedTemperature};

    /// Shorthand for a fixed-point temperature from a float.
    fn fixed(value: f64) -> FixedTemperature {
        FixedTemperature::from_f64(value).unwrap()
    }

    /// The ratio is antisymmetric in the energies and symmetric under relabeling.
    #[test]
    fn ratio_follows_its_formula() {
        assert_eq!(log_swap_acceptance(3.0_f64, 1.0, 2.0), Ok(1.5));
        assert_eq!(log_swap_acceptance(-3.0_f64, 1.0, 2.0), Ok(-1.5));
        assert_eq!(log_swap_acceptance(3.0_f64, 2.0, 1.0), Ok(-1.5));
        assert_eq!(log_swap_acceptance(7.0_f64, 4.0, 4.0), Ok(0.0));
        assert_eq!(log_swap_acceptance(0.0_f64, 0.0, 4.0), Ok(0.0));
    }

    /// A frozen replica takes any improvement and gives none up.
    #[test]
    fn zero_temperature_is_the_cold_limit() {
        assert_eq!(log_swap_acceptance(1.0e-9_f64, 0.0, 2.0), Ok(f64::INFINITY));
        assert_eq!(
            log_swap_acceptance(-1.0e-9_f64, 0.0, 2.0),
            Ok(f64::NEG_INFINITY)
        );
        assert_eq!(
            log_swap_acceptance(5.0_f64, 2.0, 0.0),
            Ok(f64::NEG_INFINITY)
        );
    }

    /// Invalid inputs are reported.
    #[test]
    fn invalid_inputs_are_reported() {
        let mut rng = Fixed::new(0);

        assert_eq!(
            log_swap_acceptance(f64::NAN, 1.0, 2.0),
            Err(Error::NonFiniteEnergy)
        );
        assert_eq!(
            log_swap_acceptance(1.0_f64, -1.0, 2.0),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(
            accept_swap_real(1.0_f64, 1.0, f64::INFINITY, &mut rng),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(rng.draws, 0);
    }

    /// The exact comparison handles ties and products beyond 128 bits.
    #[test]
    fn integer_comparison_is_exact() {
        let one = FixedTemperature::from_integer(1);
        let three = FixedTemperature::from_integer(3);

        // sample 2.0: 2 · 1 · 3 = 6 against loss · 2.
        assert!(sample_outweighs(2 << 16, one, three, 2));
        assert!(!sample_outweighs(2 << 16, one, three, 3));
        assert!(sample_outweighs((2 << 16) + 1, one, three, 3));

        let huge = FixedTemperature::from_bits(u64::MAX);
        let nearly = FixedTemperature::from_bits(u64::MAX - 1);
        assert!(sample_outweighs(u32::MAX, nearly, huge, u64::MAX));
    }

    /// Certain outcomes consume no randomness; open ones consume one word.
    #[test]
    fn integer_rule_draws_only_when_open() {
        let mut rng = Fixed::new(0);
        let (cold, hot) = (fixed(1.0), fixed(4.0));

        assert!(accept_swap_integer(9, cold, hot, &mut rng));
        assert!(accept_swap_integer(-9, hot, cold, &mut rng));
        assert!(accept_swap_integer(0, cold, hot, &mut rng));
        assert!(accept_swap_integer(-9, cold, cold, &mut rng));
        assert!(!accept_swap_integer(
            -1,
            FixedTemperature::ZERO,
            hot,
            &mut rng
        ));
        assert!(accept_swap_integer(i64::MIN, hot, cold, &mut rng));
        assert_eq!(rng.draws, 0);

        let _ = accept_swap_integer(-9, cold, hot, &mut rng);
        let _ = accept_swap_integer(9, hot, cold, &mut rng);
        assert_eq!(rng.draws, 2);
    }

    /// Over many samples the integer rate matches the exact exchange probability.
    #[test]
    fn integer_rate_matches_the_exchange_probability() {
        /// Number of evenly spaced random words tried.
        const SAMPLES: u32 = 1 << 16;
        let (cold, hot) = (fixed(1.5), fixed(4.0));

        for loss in [1_i64, 2, 5, 11] {
            let accepted = (0..SAMPLES)
                .filter(|&index| {
                    accept_swap_integer(-loss, cold, hot, &mut Fixed::new(index << 16))
                })
                .count();

            #[expect(
                clippy::cast_precision_loss,
                reason = "small integers, exactly representable"
            )]
            let expected = ((1.0 / 1.5 - 1.0 / 4.0) * -(loss as f64)).exp();
            #[expect(
                clippy::cast_precision_loss,
                reason = "counts up to 2^16, exactly representable"
            )]
            let rate = accepted as f64 / f64::from(SAMPLES);

            assert!((rate - expected).abs() < 2.0e-4, "loss {loss}: {rate}");
        }
    }
}
