//! Tests for the opt-in periodic resync of the tracked energy.

use core::num::NonZeroU64;

use proptest::prelude::{Strategy, prop_assert_eq, prop_oneof, proptest};
use rand_core::Rng;
use tempering::{Annealer, Evaluation, FromFn, Proposal, ReversibleProblem, Symmetric};
use tempering_core::{Budget, Error, Work};

use crate::rng::SplitMix64;
use crate::slotting::seeds;

/// Work units charged for one full evaluation in these tests.
const FULL_EVALUATION: u64 = 5;

/// A walker on a line whose energy is `0.1 · position` in single precision.
///
/// A tenth is not representable in binary, so the sum of many deltas of `±0.1` drifts away
/// from the energy computed from the position. That drift is what a resync removes.
#[derive(Debug, Clone, PartialEq)]
struct Drifter {
    /// Position on the line, in steps of a tenth of an energy unit.
    position: i32,
    /// If set, the full energy is reported as NaN.
    broken: bool,
}

impl Drifter {
    /// Creates a walker at a position far from zero, where rounding is coarse.
    const fn new() -> Self {
        Self {
            position: 1_000_000,
            broken: false,
        }
    }
}

impl ReversibleProblem for Drifter {
    type Move = i32;
    type Undo = i32;
    type Energy = f32;

    #[expect(
        clippy::cast_precision_loss,
        reason = "positions stay near one million, far below 2^24"
    )]
    fn energy(&self) -> f32 {
        if self.broken {
            return f32::NAN;
        }

        self.position as f32 * 0.1
    }

    fn evaluate(&self, direction: &i32) -> Evaluation<f32> {
        Evaluation::new(if *direction > 0 { 0.1 } else { -0.1 })
    }

    fn apply(&mut self, direction: &i32, _delta: f32) -> i32 {
        self.position += direction;

        *direction
    }

    fn undo(&mut self, direction: i32) {
        self.position -= direction;
    }
}

/// Steps left or right with equal probability.
struct Coin;

impl Proposal<Drifter> for Coin {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Drifter, rng: &mut R) -> i32 {
        if rng.next_u32() & 1 == 0 { 1 } else { -1 }
    }
}

/// A temperature so high that practically every step is accepted.
fn hot() -> FromFn<fn(u64) -> f32> {
    FromFn(|_| 1.0e6)
}

/// Returns a non-zero interval.
fn every(steps: u64) -> NonZeroU64 {
    NonZeroU64::new(steps).expect("test intervals are non-zero")
}

/// Returns a strategy for one budget slice of any kind, small enough to force many slices.
fn slices() -> impl Strategy<Value = Budget> {
    prop_oneof![
        (0_u32..9).prop_map(Budget::Steps),
        (0_u32..9).prop_map(Budget::Evaluations),
        (0_u64..12).prop_map(Budget::WorkUnits),
    ]
}

/// Without a resync the tracked energy drifts; that is the premise of the other tests.
#[test]
fn tracked_energy_drifts_without_resync() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(5);
    let mut annealer = Annealer::new(hot(), &problem).unwrap();

    annealer
        .advance(
            &mut problem,
            &mut Symmetric(Coin),
            &mut rng,
            &mut Budget::Steps(1_000),
        )
        .unwrap();

    assert_ne!(
        annealer.state().energy.to_bits(),
        problem.energy().to_bits()
    );
}

/// After every full interval the tracked energy is a fresh evaluation, bit for bit.
#[test]
fn tracked_energy_is_fresh_after_every_interval() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(5);
    let mut annealer = Annealer::new(hot(), &problem)
        .unwrap()
        .with_resync_interval(every(50), FULL_EVALUATION);

    for _ in 0..20 {
        annealer
            .advance(
                &mut problem,
                &mut Symmetric(Coin),
                &mut rng,
                &mut Budget::Steps(50),
            )
            .unwrap();

        assert_eq!(
            annealer.state().energy.to_bits(),
            problem.energy().to_bits()
        );
    }

    assert_eq!(annealer.state().step, 1_000);
}

/// `step` reports the energy after the resync it triggered.
#[test]
fn step_reports_the_resynced_energy() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(9);
    let mut annealer = Annealer::new(hot(), &problem)
        .unwrap()
        .with_resync_interval(every(1), FULL_EVALUATION);

    for _ in 0..200 {
        let report = annealer
            .step(&mut problem, &mut Symmetric(Coin), &mut rng)
            .unwrap();

        assert_eq!(report.energy.to_bits(), problem.energy().to_bits());
    }
}

/// A resync is charged to the step that triggers it: one evaluation and the stated work.
#[test]
fn resync_is_charged_to_the_triggering_step() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(2);
    let mut annealer = Annealer::new(hot(), &problem)
        .unwrap()
        .with_resync_interval(every(4), FULL_EVALUATION);

    let progress = annealer
        .advance(
            &mut problem,
            &mut Symmetric(Coin),
            &mut rng,
            &mut Budget::Steps(10),
        )
        .unwrap();

    // Ten proposals, and resyncs after steps 4 and 8.
    assert_eq!(progress.spent, Work::new(10, 12, 10 + 2 * FULL_EVALUATION));
}

/// A work budget that covers the proposal but not the resync behind it stops before both.
#[test]
fn unaffordable_resync_keeps_the_step_pending() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(2);
    let mut annealer = Annealer::new(hot(), &problem)
        .unwrap()
        .with_resync_interval(every(2), FULL_EVALUATION);
    let mut budget = Budget::WorkUnits(1 + FULL_EVALUATION);

    let progress = annealer
        .advance(&mut problem, &mut Symmetric(Coin), &mut rng, &mut budget)
        .unwrap();

    assert_eq!(progress.spent.steps, 1);
    assert_eq!(budget, Budget::WorkUnits(FULL_EVALUATION));
    assert_eq!(annealer.state().step, 1);
}

/// A NaN from the periodic evaluation is reported after the step was counted and charged.
#[test]
fn failing_resync_is_reported() {
    let mut problem = Drifter::new();
    let mut rng = SplitMix64::new(2);
    let mut annealer = Annealer::new(hot(), &problem)
        .unwrap()
        .with_resync_interval(every(3), FULL_EVALUATION);
    let mut budget = Budget::Steps(10);
    problem.broken = true;

    let result = annealer.advance(&mut problem, &mut Symmetric(Coin), &mut rng, &mut budget);

    assert_eq!(result.unwrap_err(), Error::NonFiniteEnergy);
    assert_eq!(annealer.state().step, 3);
    assert_eq!(budget, Budget::Steps(7));
}

proptest! {
    /// With a periodic resync, slicing a run into arbitrary budgets still does not change
    /// its path or its tracked energies.
    #[test]
    fn slicing_does_not_change_a_resynced_run(
        seed in seeds(),
        interval in 1_u64..7,
        budgets in proptest::collection::vec(slices(), 0..40),
    ) {
        let mut sliced_problem = Drifter::new();
        let mut sliced_rng = SplitMix64::new(seed);
        let mut sliced = Annealer::new(hot(), &sliced_problem)
            .unwrap()
            .with_resync_interval(every(interval), FULL_EVALUATION);

        for mut budget in budgets {
            sliced
                .advance(&mut sliced_problem, &mut Symmetric(Coin), &mut sliced_rng, &mut budget)
                .unwrap();
        }

        let mut whole_problem = Drifter::new();
        let mut whole_rng = SplitMix64::new(seed);
        let mut whole = Annealer::new(hot(), &whole_problem)
            .unwrap()
            .with_resync_interval(every(interval), FULL_EVALUATION);

        for _ in 0..sliced.state().step {
            whole.step(&mut whole_problem, &mut Symmetric(Coin), &mut whole_rng).unwrap();
        }

        prop_assert_eq!(&sliced_problem, &whole_problem);
        prop_assert_eq!(sliced.state(), whole.state());
    }
}
