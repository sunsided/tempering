//! Kani proof harnesses for the annealing kernel.
//!
//! Compiled only by `cargo kani`, which sets `cfg(kani)`. The harnesses check the three
//! promises the report asks to have proven rather than sampled:
//!
//! 1. applying and undoing a move restores the state,
//! 2. the cached delta agrees with the full energy for every move of a tiny domain,
//! 3. an annealer never spends more than the budget it was handed.
//!
//! [`Ring`] is the tiny domain: three spins with symbolic couplings, small enough for the
//! solver to enumerate and large enough for a move to touch two energy terms and a cache.
//! The fixed-point arithmetic of integer acceptance has its own harnesses next to the code,
//! in `integer::proofs`. Run everything with `task verify:kani`.

mod ring;

use core::convert::Infallible;

use rand_core::TryRng;

use self::ring::{AnySite, Ring, SITES};
use crate::{
    AnnealState, Annealer, Budget, Constant, FixedTemperature, ReversibleProblem, StopReason,
    Symmetric, Threshold, contract,
};

/// A generator whose every output is chosen by the solver.
///
/// A property proven with it holds for every sequence of random numbers, not only for the
/// sequences some seed produces.
pub(crate) struct AnyRng;

impl TryRng for AnyRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(kani::any())
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        Ok(kani::any())
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for byte in dst {
            *byte = kani::any();
        }

        Ok(())
    }
}

/// A generator that fails the proof when it is asked for anything.
///
/// Proves that a decision is made without randomness.
pub(crate) struct NeverDrawn;

impl TryRng for NeverDrawn {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        panic!("the decision must not draw a random number")
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        panic!("the decision must not draw a random number")
    }

    fn try_fill_bytes(&mut self, _dst: &mut [u8]) -> Result<(), Infallible> {
        panic!("the decision must not draw a random number")
    }
}

/// Returns a budget of any variant, with at most `limit` left.
fn any_budget(limit: u32) -> Budget {
    let left: u32 = kani::any();
    kani::assume(left <= limit);

    match kani::any::<u8>() % 3 {
        0 => Budget::Steps(left),
        1 => Budget::Evaluations(left),
        _ => Budget::WorkUnits(u64::from(left)),
    }
}

/// Returns any site of the ring.
fn any_site() -> usize {
    let site: usize = kani::any();
    kani::assume(site < SITES);

    site
}

/// Applying and undoing any move restores every ring, its cached energy included.
#[kani::proof]
// Comparing the arrays of two rings is a byte loop over all of them.
#[kani::unwind(14)]
fn apply_then_undo_restores_the_state() {
    let mut ring = Ring::any();

    assert!(contract::undo_restores(&mut ring, &any_site()));
}

/// The delta of every move on every ring equals the difference of the full energies.
#[kani::proof]
#[kani::unwind(5)]
fn cached_delta_equals_the_full_energy_difference() {
    let mut ring = Ring::any();

    assert!(contract::delta_residual(&mut ring, &any_site()) == 0);
}

/// The running total a ring maintains stays equal to a recomputation after any two moves.
#[kani::proof]
#[kani::unwind(5)]
fn cached_energy_follows_the_moves() {
    let mut ring = Ring::any();

    for _ in 0..2 {
        let site = any_site();
        let delta = ring.evaluate(&site).delta;
        let _undo = ring.apply(&site, delta);

        assert!(ReversibleProblem::energy(&ring) == ring.recomputed_energy());
    }
}

/// Evaluating a move and rolling the trial back leaves the ring untouched.
#[kani::proof]
// Comparing the arrays of two rings is a byte loop over all of them.
#[kani::unwind(14)]
fn rollback_restores_the_state() {
    let mut ring = Ring::any();

    assert!(contract::rollback_restores(&mut ring, &any_site()));
}

/// Checks that one `advance` stayed within `supplied` and kept the energies consistent.
fn assert_within_budget(
    state: &AnnealState<i32>,
    ring: &Ring,
    supplied: Budget,
    left: Budget,
    progress: crate::Progress,
) {
    let spent = supplied.relevant(progress.spent);

    assert!(spent <= supplied.remaining());
    assert!(left.remaining() + spent == supplied.remaining());
    assert!(u64::from(progress.spent.steps) == state.step);
    assert!(progress.stop == StopReason::BudgetExhausted);
    assert!(state.energy == ring.recomputed_energy());
    assert!(state.best_energy <= state.energy);
}

/// A hill climber never spends more than its budget, whatever the moves cost and whichever
/// counter the budget limits, and its energy bookkeeping matches the state it leaves.
#[kani::proof]
#[kani::unwind(6)]
fn hill_climbing_never_exceeds_the_budget() {
    let mut ring = Ring::any();
    let mut annealer = Annealer::hill_climbing(&ring).unwrap();
    let supplied = any_budget(2);
    let mut budget = supplied;

    let progress = annealer
        .advance(
            &mut ring,
            &mut Symmetric(AnySite),
            &mut NeverDrawn,
            &mut budget,
        )
        .unwrap();

    assert_within_budget(annealer.state(), &ring, supplied, budget, progress);
    assert!(annealer.state().energy <= annealer.state().best_energy);
}

/// Threshold accepting, which also takes worsening moves, never spends more than its budget.
#[kani::proof]
#[kani::unwind(6)]
fn threshold_accepting_never_exceeds_the_budget() {
    let mut ring = Ring::any();
    let threshold = Constant(FixedTemperature::from_bits(kani::any()));
    let mut annealer = Annealer::threshold_accepting(threshold, &ring).unwrap();
    let supplied = any_budget(2);
    let mut budget = supplied;

    let progress = annealer
        .advance(
            &mut ring,
            &mut Symmetric(AnySite),
            &mut NeverDrawn,
            &mut budget,
        )
        .unwrap();

    assert_within_budget(annealer.state(), &ring, supplied, budget, progress);
}

/// Handing a budget over in two slices spends, in total, no more than the two slices, and a
/// proposal that did not fit the first slice is kept instead of being lost or charged twice.
#[kani::proof]
#[kani::unwind(5)]
fn sliced_budgets_add_up() {
    let mut ring = Ring::any();
    let mut annealer = Annealer::hill_climbing(&ring).unwrap();
    let (first, second) = (any_budget(1), any_budget(1));
    let (mut first_left, mut second_left) = (first, second);
    let mut proposal = Symmetric(AnySite);

    let before = annealer
        .advance(&mut ring, &mut proposal, &mut NeverDrawn, &mut first_left)
        .unwrap();
    let pending = annealer.has_pending();
    let after = annealer
        .advance(&mut ring, &mut proposal, &mut NeverDrawn, &mut second_left)
        .unwrap();

    assert!(first.relevant(before.spent) <= first.remaining());
    assert!(second.relevant(after.spent) <= second.remaining());
    assert!(!pending || matches!(first, Budget::WorkUnits(_)));
    assert!(annealer.state().step == u64::from(before.spent.steps) + u64::from(after.spent.steps));
    assert!(annealer.state().energy == ring.recomputed_energy());
}

/// The threshold rule accepts exactly the moves whose rise is within the threshold.
#[kani::proof]
fn threshold_rule_matches_its_definition() {
    use crate::Acceptance;

    let delta: i32 = kani::any();
    let bits: u64 = kani::any();
    let zero = crate::FixedLogProbability::ZERO;

    let accepted = Threshold
        .accept(
            delta,
            FixedTemperature::from_bits(bits),
            zero,
            zero,
            &mut NeverDrawn,
        )
        .unwrap();

    assert!(accepted == ((i128::from(delta) << 16) <= i128::from(bits)));
}
