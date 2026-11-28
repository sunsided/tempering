//! Tests for exact, never-overdrawn budget consumption.

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use tempering::{Annealer, Geometric, Symmetric};
use tempering_core::{Budget, StopReason};

use crate::rng::SplitMix64;
use crate::slotting::{MAX_WORK, Slotting, UniformReassign, seeds, slottings};

/// The schedule used by all budget tests; warm enough that both outcomes occur.
fn schedule() -> Geometric<f64> {
    Geometric::new(50.0, 0.98).expect("valid schedule parameters")
}

proptest! {
    /// A step budget of `n` processes exactly `n` proposals and ends at zero.
    #[test]
    fn step_budget_is_consumed_exactly(
        mut problem in slottings(),
        seed in seeds(),
        steps in 0_u32..300,
    ) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(schedule(), &problem).unwrap();
        let mut budget = Budget::Steps(steps);

        let progress = annealer
            .advance(&mut problem, &mut Symmetric(UniformReassign), &mut rng, &mut budget)
            .unwrap();

        prop_assert_eq!(budget, Budget::Steps(0));
        prop_assert_eq!(progress.stop, StopReason::BudgetExhausted);
        prop_assert_eq!(progress.spent.steps, steps);
        prop_assert_eq!(progress.spent.evaluations, steps);
        prop_assert_eq!(annealer.state().step, u64::from(steps));
        prop_assert_eq!(annealer.state().stats.proposals(), u64::from(steps));
        prop_assert!(!annealer.has_pending());
    }

    /// An evaluation budget of `n` allows exactly `n` delta evaluations.
    #[test]
    fn evaluation_budget_is_consumed_exactly(
        mut problem in slottings(),
        seed in seeds(),
        evaluations in 0_u32..300,
    ) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(schedule(), &problem).unwrap();
        let mut budget = Budget::Evaluations(evaluations);

        let progress = annealer
            .advance(&mut problem, &mut Symmetric(UniformReassign), &mut rng, &mut budget)
            .unwrap();

        prop_assert_eq!(budget, Budget::Evaluations(0));
        prop_assert_eq!(progress.spent.evaluations, evaluations);
        prop_assert_eq!(annealer.state().step, u64::from(evaluations));
    }

    /// A work-unit budget is never overdrawn, and what is left is less than one move costs.
    #[test]
    fn work_budget_is_never_overdrawn(
        mut problem in slottings(),
        seed in seeds(),
        work in 0_u64..600,
    ) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(schedule(), &problem).unwrap();
        let mut budget = Budget::WorkUnits(work);

        let progress = annealer
            .advance(&mut problem, &mut Symmetric(UniformReassign), &mut rng, &mut budget)
            .unwrap();

        prop_assert_eq!(progress.spent.work_units + budget.remaining(), work);
        prop_assert!(budget.remaining() < MAX_WORK);
        prop_assert_eq!(annealer.has_pending(), !budget.is_exhausted());
        prop_assert!(progress.spent.work_units >= u64::from(progress.spent.steps));
        prop_assert!(progress.spent.work_units <= u64::from(progress.spent.steps) * MAX_WORK);
    }

    /// With a step limit, a generous budget is charged only for the steps that ran.
    #[test]
    fn step_limit_stops_before_the_budget(
        mut problem in slottings(),
        seed in seeds(),
        limit in 0_u64..200,
    ) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(schedule(), &problem).unwrap().with_step_limit(limit);
        let mut budget = Budget::Steps(1_000);

        let progress = annealer
            .advance(&mut problem, &mut Symmetric(UniformReassign), &mut rng, &mut budget)
            .unwrap();

        prop_assert_eq!(progress.stop, StopReason::Completed);
        prop_assert!(progress.is_finished());
        prop_assert_eq!(u64::from(progress.spent.steps), limit);
        prop_assert_eq!(budget.remaining(), 1_000 - limit);
        prop_assert!(annealer.is_complete());
    }
}

/// A work budget smaller than the pending move makes no progress and loses nothing.
#[test]
fn unaffordable_move_is_kept_not_dropped() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(7);
    let mut proposal = Symmetric(UniformReassign);
    let mut annealer = Annealer::new(schedule(), &problem).unwrap();

    // Find a point where the next move costs more than one unit.
    while !annealer.has_pending() {
        let mut one = Budget::WorkUnits(1);
        annealer
            .advance(&mut problem, &mut proposal, &mut rng, &mut one)
            .unwrap();
    }

    let steps_before = annealer.state().step;
    let rng_before = rng.clone();
    let mut one = Budget::WorkUnits(1);
    let progress = annealer
        .advance(&mut problem, &mut proposal, &mut rng, &mut one)
        .unwrap();

    assert_eq!(progress.spent.steps, 0);
    assert_eq!(one, Budget::WorkUnits(1));
    assert_eq!(annealer.state().step, steps_before);
    assert_eq!(rng, rng_before, "a kept proposal must not be drawn again");
    assert!(annealer.has_pending());
}
