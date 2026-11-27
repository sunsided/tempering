//! The Metropolis-Hastings acceptance rule in integer arithmetic.

use core::cmp::Ordering;

use rand_core::Rng;

use super::neg_ln_unit_sample;
use crate::{Error, FixedLogProbability, FixedTemperature};

/// Decides acceptance of a move with integer energy change `delta` from an asymmetric
/// proposal kernel.
///
/// Returns `true` with probability `min(1, exp(-delta / temperature + c))`, where
/// `c = log_q_reverse - log_q_forward` is the Hastings correction. This is the integer
/// counterpart of [`log_acceptance`](crate::log_acceptance) followed by
/// [`decide`](crate::decide). With `u` uniform in `(0, 1]`, accepting means
///
/// ```text
/// ln u < -delta / T + c   ⇔   delta < T · (-ln u + c)
/// ```
///
/// and the right-hand form is evaluated exactly in fixed point, without a division and
/// without floating point. The sampled `-ln u` carries the approximation described at
/// [`accept_integer`](crate::accept_integer). With both log-probabilities equal, the
/// decision and the random numbers consumed are exactly those of `accept_integer`.
///
/// Unlike the symmetric rule, an improving move can be rejected: a kernel that proposes a
/// move much more eagerly than its reverse pays for that here.
///
/// Edge cases follow the floating-point rule:
///
/// - A reverse log-probability of [`NEVER`](FixedLogProbability::NEVER) marks an
///   irreversible move, which is never accepted.
/// - At a temperature of zero, improving moves are accepted and worsening ones rejected
///   whatever the correction is; a move that leaves the energy unchanged is accepted with
///   probability `min(1, exp(c))`.
/// - A factor `-ln u + c` beyond ±65536 saturates there.
///
/// # Random number consumption
///
/// This is part of the reproducibility contract:
///
/// - irreversible move: rejected, nothing is drawn.
/// - temperature zero and `delta != 0`: decided, nothing is drawn.
/// - `delta <= temperature · c` (for a symmetric kernel: `delta <= 0`): accepted, nothing
///   is drawn.
/// - otherwise: exactly one `next_u32` is drawn.
///
/// # Errors
///
/// Returns [`Error::InvalidProbability`] if `log_q_forward` is
/// [`NEVER`](FixedLogProbability::NEVER): a move that was proposed cannot have had a
/// probability of zero.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroU32;
/// use temper_san::rng::Xoshiro128PlusPlus;
/// use temper_san::{FixedLogProbability, FixedTemperature, accept_integer_hastings};
///
/// let mut rng = Xoshiro128PlusPlus::seed_from_u64(1);
/// let warm = FixedTemperature::from_integer(10);
/// let ten = NonZeroU32::new(10).expect("ten is not zero");
/// let rare = FixedLogProbability::from_ratio(1, ten);
/// let common = FixedLogProbability::from_ratio(9, ten);
///
/// // Proposed rarely, reversed often: the correction ln 9 outweighs a worsening of 20.
/// assert_eq!(accept_integer_hastings(20, warm, rare, common, &mut rng), Ok(true));
///
/// // A move that cannot be reversed is never accepted, however good it is.
/// let never = FixedLogProbability::NEVER;
/// assert_eq!(accept_integer_hastings(-99, warm, rare, never, &mut rng), Ok(false));
/// ```
pub fn accept_integer_hastings<R: Rng + ?Sized>(
    delta: i64,
    temperature: FixedTemperature,
    log_q_forward: FixedLogProbability,
    log_q_reverse: FixedLogProbability,
    rng: &mut R,
) -> Result<bool, Error> {
    if log_q_forward.is_never() {
        return Err(Error::InvalidProbability);
    }

    if log_q_reverse.is_never() {
        return Ok(false);
    }

    let correction = i64::from(log_q_reverse.to_bits()) - i64::from(log_q_forward.to_bits());

    if temperature.is_zero() {
        return Ok(accept_frozen(delta, correction, rng));
    }

    if compare_to_product(delta, temperature, correction) != Ordering::Greater {
        return Ok(true);
    }

    let factor = i64::from(neg_ln_unit_sample(rng)) + correction;

    Ok(compare_to_product(delta, temperature, factor) == Ordering::Less)
}

/// Decides at a temperature of zero, where only the sign of `delta` matters.
///
/// A move that leaves the energy unchanged is the one case the correction still decides:
/// it is accepted if `ln u < correction`.
fn accept_frozen<R: Rng + ?Sized>(delta: i64, correction: i64, rng: &mut R) -> bool {
    match delta.cmp(&0) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => correction >= 0 || i64::from(neg_ln_unit_sample(rng)) + correction > 0,
    }
}

/// Compares `delta` with `temperature · factor`, where `factor` is in units of `2^-16`.
///
/// The product has 32 fractional bits and is compared without rounding. The magnitude of
/// `factor` saturates at `2^32 - 1`.
pub(super) const fn compare_to_product(
    delta: i64,
    temperature: FixedTemperature,
    factor: i64,
) -> Ordering {
    let magnitude = factor.unsigned_abs();
    let magnitude = if magnitude > u32::MAX as u64 {
        u32::MAX as u64
    } else {
        magnitude
    };

    let bits = temperature.to_bits();
    let low = (bits & 0xFFFF_FFFF) * magnitude;
    let whole = (bits >> 32) * magnitude + (low >> 32);
    let has_fraction = low & 0xFFFF_FFFF != 0;

    let magnitude_order = compare_to_magnitude(delta.unsigned_abs(), whole, has_fraction);

    match (delta < 0, factor.is_negative()) {
        (false, false) => magnitude_order,
        (true, true) => magnitude_order.reverse(),
        (true, false) => Ordering::Less,
        (false, true) if delta == 0 => magnitude_order.reverse(),
        (false, true) => Ordering::Greater,
    }
}

/// Compares `value` with the number `whole + fraction`, where the fraction is below one and
/// non-zero exactly if `has_fraction`.
const fn compare_to_magnitude(value: u64, whole: u64, has_fraction: bool) -> Ordering {
    if value < whole {
        Ordering::Less
    } else if value > whole {
        Ordering::Greater
    } else if has_fraction {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use super::{accept_integer_hastings, compare_to_product};
    use crate::integer::neg_ln_unit_sample;
    use crate::integer::tests::Fixed;
    use crate::{Error, FixedLogProbability, FixedTemperature, accept_integer};

    /// Shorthand for a log-probability from a float.
    fn log(value: f64) -> FixedLogProbability {
        FixedLogProbability::from_f64(value).unwrap()
    }

    /// The exact comparison agrees with wide integer arithmetic for both signs.
    #[test]
    fn comparison_matches_the_wide_reference() {
        let temperatures = [0_u64, 1, 1 << 15, 3 << 16, 0x1234_5678_9ABC, u64::MAX >> 16];
        let factors = [-(5_i64 << 16), -98_304, -1, 0, 1, 98_304, 7 << 16, 1 << 31];
        let deltas = [i64::MIN, -1_000_000, -7, -1, 0, 1, 6, 21, 1 << 40, i64::MAX];

        for bits in temperatures {
            for factor in factors {
                for delta in deltas {
                    let product = i128::from(bits) * i128::from(factor);
                    let reference = (i128::from(delta) << 32).cmp(&product);
                    let temperature = FixedTemperature::from_bits(bits);

                    assert_eq!(
                        compare_to_product(delta, temperature, factor),
                        reference,
                        "{delta} against {bits} times {factor}"
                    );
                }
            }
        }
    }

    /// Factors beyond the saturation bound compare like the bound.
    #[test]
    fn comparison_saturates_the_factor() {
        let one = FixedTemperature::from_integer(1);

        assert_eq!(
            compare_to_product(70_000, one, i64::MAX),
            compare_to_product(70_000, one, i64::from(u32::MAX))
        );
        assert_eq!(compare_to_product(-70_000, one, i64::MIN), Ordering::Less);
    }

    /// With equal log-probabilities the rule is the symmetric one, draw for draw.
    #[test]
    fn equal_probabilities_reduce_to_the_symmetric_rule() {
        let warm = FixedTemperature::from_f64(3.5).unwrap();
        let both = log(-2.25);

        for delta in [-3_i64, 0, 1, 4, 30] {
            for word in [0_u32, 0x0100_0000, 0x4000_0000, 0xC000_0000, u32::MAX] {
                let mut plain = Fixed::new(word);
                let mut corrected = Fixed::new(word);

                assert_eq!(
                    accept_integer_hastings(delta, warm, both, both, &mut corrected),
                    Ok(accept_integer(delta, warm, &mut plain))
                );
                assert_eq!(corrected.draws, plain.draws);
            }
        }
    }

    /// Certain outcomes consume no randomness; open ones consume exactly one word.
    #[test]
    fn draws_only_when_the_outcome_is_open() {
        let warm = FixedTemperature::from_integer(10);
        let mut rng = Fixed::new(0);

        // ln alpha = -20 / 10 + 3 > 0: certain.
        assert_eq!(
            accept_integer_hastings(20, warm, log(-3.0), log(0.0), &mut rng),
            Ok(true)
        );
        assert_eq!(
            accept_integer_hastings(-5, warm, log(0.0), FixedLogProbability::NEVER, &mut rng),
            Ok(false)
        );
        assert_eq!(
            accept_integer_hastings(1, FixedTemperature::ZERO, log(-9.0), log(0.0), &mut rng),
            Ok(false)
        );
        assert_eq!(
            accept_integer_hastings(-1, FixedTemperature::ZERO, log(0.0), log(-9.0), &mut rng),
            Ok(true)
        );
        assert_eq!(rng.draws, 0);

        // An improving move against the correction is open.
        let _ = accept_integer_hastings(-5, warm, log(0.0), log(-1.0), &mut rng);
        assert_eq!(rng.draws, 1);
    }

    /// An improving move is rejected when the correction outweighs it and the sample is
    /// unlucky.
    #[test]
    fn improving_moves_can_be_rejected() {
        let warm = FixedTemperature::from_integer(10);

        // ln alpha = 0.5 - 1 = -0.5. u = 1 rejects, u near zero accepts.
        assert_eq!(
            accept_integer_hastings(-5, warm, log(0.0), log(-1.0), &mut Fixed::new(u32::MAX)),
            Ok(false)
        );
        assert_eq!(
            accept_integer_hastings(-5, warm, log(0.0), log(-1.0), &mut Fixed::new(0)),
            Ok(true)
        );
    }

    /// At zero temperature a move without energy change is decided by the correction.
    #[test]
    fn frozen_ties_follow_the_correction() {
        let frozen = FixedTemperature::ZERO;
        let mut unused = Fixed::new(0);

        assert_eq!(
            accept_integer_hastings(0, frozen, log(-1.0), log(0.0), &mut unused),
            Ok(true)
        );
        assert_eq!(unused.draws, 0);
        assert_eq!(
            accept_integer_hastings(0, frozen, log(0.0), log(-1.0), &mut Fixed::new(u32::MAX)),
            Ok(false)
        );
        assert_eq!(
            accept_integer_hastings(0, frozen, log(0.0), log(-1.0), &mut Fixed::new(0)),
            Ok(true)
        );
    }

    /// A frozen tie is accepted only if the sample strictly outweighs the correction: with
    /// `-ln u` equal to the deficit, `ln u < correction` is false.
    #[test]
    fn frozen_ties_reject_a_sample_equal_to_the_correction() {
        let frozen = FixedTemperature::ZERO;
        let word = 1_u32 << 31;
        let sample = i32::try_from(neg_ln_unit_sample(&mut Fixed::new(word))).unwrap();
        let reverse = FixedLogProbability::ZERO;

        assert!(sample > 1);
        assert_eq!(
            accept_integer_hastings(
                0,
                frozen,
                FixedLogProbability::from_bits(sample),
                reverse,
                &mut Fixed::new(word)
            ),
            Ok(false)
        );
        assert_eq!(
            accept_integer_hastings(
                0,
                frozen,
                FixedLogProbability::from_bits(sample - 1),
                reverse,
                &mut Fixed::new(word)
            ),
            Ok(true)
        );
    }

    /// A proposed move with a forward probability of zero is a contradiction.
    #[test]
    fn impossible_forward_probability_is_reported() {
        let never = FixedLogProbability::NEVER;
        let warm = FixedTemperature::from_integer(1);

        assert_eq!(
            accept_integer_hastings(0, warm, never, log(0.0), &mut Fixed::new(0)),
            Err(Error::InvalidProbability)
        );
        assert_eq!(
            accept_integer_hastings(0, warm, never, never, &mut Fixed::new(0)),
            Err(Error::InvalidProbability)
        );
    }

    /// Over many samples the acceptance rate matches the corrected Boltzmann factor.
    #[test]
    fn acceptance_rate_matches_the_corrected_factor() {
        /// Number of evenly spaced random words tried.
        const SAMPLES: u32 = 1 << 16;
        let temperature = FixedTemperature::from_f64(3.5).unwrap();

        for (delta, forward, reverse) in [
            (5_i64, -0.5, -1.5),
            (5, -1.5, -0.5),
            (-2, -0.25, -2.0),
            (12, -3.0, -0.125),
        ] {
            let accepted = (0..SAMPLES)
                .filter(|&index| {
                    let mut rng = Fixed::new(index << 16);

                    accept_integer_hastings(
                        delta,
                        temperature,
                        log(forward),
                        log(reverse),
                        &mut rng,
                    )
                    .unwrap()
                })
                .count();

            #[expect(
                clippy::cast_precision_loss,
                reason = "small integers, exactly representable"
            )]
            let expected = (-(delta as f64) / 3.5 + reverse - forward).exp().min(1.0);
            #[expect(
                clippy::cast_precision_loss,
                reason = "counts up to 2^16, exactly representable"
            )]
            let rate = accepted as f64 / f64::from(SAMPLES);

            assert!((rate - expected).abs() < 2.0e-4, "delta {delta}: {rate}");
        }
    }
}
