//! Kani proof harnesses for the fixed-point arithmetic of integer acceptance.
//!
//! The acceptance rules for integer energies multiply and compare 64-bit quantities in
//! 32-bit halves, because the targets they are written for have no wide multiplier. These
//! harnesses check two things:
//!
//! - for *all* inputs, that no intermediate overflows, no table access leaves the table and
//!   every rule answers without a panic (Kani checks arithmetic overflow on every operation);
//! - that each split computation equals the obvious 128-bit one. Equivalence of two
//!   multipliers is the classic hard case for a SAT solver, so these harnesses bound the
//!   operands to [`WIDE_BITS`] and [`FACTOR_BITS`] bits. The bounds still cover both halves
//!   of the split, every sign combination and every carry between the halves; the unit
//!   tests cover the full range at chosen points.

use core::cmp::Ordering;

use super::{
    accept_integer, accept_integer_hastings, below_threshold, log2_q16, neg_ln_unit_sample,
};
use crate::proofs::{AnyRng, NeverDrawn};
use crate::{FixedLogProbability, FixedTemperature};

/// Upper bound of `-ln u` in units of `2^-16`: `31 * ln 2 * 2^16`, rounded up.
const MAX_SAMPLE: u32 = 1_408_218;

/// Bits of a temperature in the equivalence proofs: past the 32-bit split.
const WIDE_BITS: u32 = 36;

/// Bits of a sample or factor in the equivalence proofs.
const FACTOR_BITS: u32 = 8;

/// Returns any raw temperature of at most [`WIDE_BITS`] bits.
fn any_bounded_temperature() -> u64 {
    let bits: u64 = kani::any();
    kani::assume(bits >> WIDE_BITS == 0);

    bits
}

/// The split 64-by-32-bit comparison agrees with the 128-bit product.
#[kani::proof]
fn threshold_comparison_matches_the_wide_product() {
    let delta: u64 = kani::any();
    let bits = any_bounded_temperature();
    let sample: u32 = kani::any();
    kani::assume(sample >> FACTOR_BITS == 0);
    let product = u128::from(bits) * u128::from(sample);

    let below = below_threshold(delta, FixedTemperature::from_bits(bits), sample);

    assert!(below == ((u128::from(delta) << 32) < product));
}

/// The table logarithm never leaves its table, never overflows and stays in `[0, 32)`.
#[kani::proof]
fn log2_stays_in_range() {
    let value: u32 = kani::any();
    let log = log2_q16(value);

    assert!(log < 32 << 16);
    assert!(value == 0 || log >> 16 == value.ilog2());
}

/// The table logarithm is exact for powers of two.
#[kani::proof]
fn log2_is_exact_for_powers_of_two() {
    let exponent: u32 = kani::any();
    kani::assume(exponent < u32::BITS);

    assert!(log2_q16(1 << exponent) == exponent << 16);
}

/// The sample `-ln u` stays within the bound the comparison code relies on.
#[kani::proof]
fn sample_stays_within_its_bound() {
    assert!(neg_ln_unit_sample(&mut AnyRng) <= MAX_SAMPLE);
}

/// A move that does not raise the energy is accepted at every temperature, without a draw.
#[kani::proof]
fn improving_moves_are_always_accepted() {
    let delta: i64 = kani::any();
    kani::assume(delta <= 0);
    let temperature = FixedTemperature::from_bits(kani::any());

    assert!(accept_integer(delta, temperature, &mut NeverDrawn));
}

/// At a temperature of zero every worsening move is rejected, without a draw.
#[kani::proof]
fn zero_temperature_rejects_worsening_moves() {
    let delta: i64 = kani::any();
    kani::assume(delta > 0);

    assert!(!accept_integer(
        delta,
        FixedTemperature::ZERO,
        &mut NeverDrawn
    ));
}

/// A worsening move at a positive temperature consumes exactly one draw.
///
/// What it does with the draw is `below_threshold`, proven against the wide product above;
/// composing both in one harness is out of reach for the solver.
#[kani::proof]
fn worsening_moves_draw_exactly_once() {
    let delta: i64 = kani::any();
    kani::assume(delta > 0);
    let bits: u64 = kani::any();
    kani::assume(bits > 0);
    let mut rng = Counting(0);

    let _ = accept_integer(delta, FixedTemperature::from_bits(bits), &mut rng);

    assert!(rng.0 == 1);
}

/// The corrected rule never overflows or panics, and reports only an impossible forward
/// probability as an error.
#[kani::proof]
fn hastings_rule_is_total() {
    let forward = FixedLogProbability::from_bits(kani::any());
    let reverse = FixedLogProbability::from_bits(kani::any());
    let temperature = FixedTemperature::from_bits(kani::any());

    let decision = accept_integer_hastings(kani::any(), temperature, forward, reverse, &mut AnyRng);

    assert!(decision.is_err() == forward.is_never());
    assert!(!reverse.is_never() || decision != Ok(true));
}

/// The comparison of a signed delta with a signed product agrees with 128-bit arithmetic.
#[kani::proof]
fn signed_comparison_matches_the_wide_product() {
    let delta: i64 = kani::any();
    let bits = any_bounded_temperature();
    let factor: i64 = kani::any();
    kani::assume(factor.unsigned_abs() >> FACTOR_BITS == 0);

    let order =
        super::hastings::compare_to_product(delta, FixedTemperature::from_bits(bits), factor);
    let wide: Ordering = (i128::from(delta) << 32).cmp(&(i128::from(bits) * i128::from(factor)));

    assert!(order == wide);
}

/// Both comparisons are free of overflow for every input, saturated factors included.
#[kani::proof]
fn comparisons_never_overflow() {
    let temperature = FixedTemperature::from_bits(kani::any());

    let _ = below_threshold(kani::any(), temperature, kani::any());
    let _ = super::hastings::compare_to_product(kani::any(), temperature, kani::any());
}

/// A generator that counts its draws and always returns zero.
struct Counting(u32);

impl rand_core::TryRng for Counting {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        self.0 += 1;

        Ok(0)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        self.0 += 1;

        Ok(0)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.0 += 1;
        dst.fill(0);

        Ok(())
    }
}

/// A generator that returns the same word on every draw, to feed two rules the same sample.
struct Replay(u32);

impl rand_core::TryRng for Replay {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(u64::from(self.0))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        dst.fill(0);

        Ok(())
    }
}
