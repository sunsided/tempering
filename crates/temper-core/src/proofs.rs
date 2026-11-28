//! Kani proof harnesses for budgets and scratch memory.
//!
//! Compiled only by `cargo kani`, which sets `cfg(kani)`. Each harness states a property for
//! *every* input instead of sampling some, so a counterexample here is a real overdraft or a
//! real out-of-bounds access. Run them with `task verify:kani`.

use crate::{Budget, Cost, Error, Scratch, Workspace};

/// Number of charges the sequence proofs unroll.
const CHARGES: usize = 4;

/// Returns a budget of any variant with any amount left.
fn any_budget() -> Budget {
    match kani::any::<u8>() % 3 {
        0 => Budget::Steps(kani::any()),
        1 => Budget::Evaluations(kani::any()),
        _ => Budget::WorkUnits(kani::any()),
    }
}

/// Returns a cost with any three counters.
fn any_cost() -> Cost {
    Cost::new(kani::any(), kani::any(), kani::any())
}

/// A charge either deducts exactly the limited counter or changes nothing, and never wraps.
#[kani::proof]
fn charge_deducts_exactly_or_refuses() {
    let mut budget = any_budget();
    let cost = any_cost();
    let before = budget;

    match budget.charge(cost) {
        Ok(()) => {
            assert!(before.can_afford(cost));
            assert!(budget.remaining() + budget.relevant(cost) == before.remaining());
        }
        Err(error) => {
            assert!(error == Error::BudgetExceeded);
            assert!(!before.can_afford(cost));
            assert!(budget == before);
        }
    }
}

/// A charge never turns one kind of budget into another.
#[kani::proof]
fn charge_keeps_the_variant() {
    let mut budget = any_budget();
    let before = budget;

    let _ = budget.charge(any_cost());

    assert!(core::mem::discriminant(&budget) == core::mem::discriminant(&before));
}

/// However a solver slices its work, the accepted charges never add up to more than the
/// budget it was handed.
#[kani::proof]
#[kani::unwind(5)]
fn accepted_charges_never_exceed_the_budget() {
    let mut budget = any_budget();
    let supplied = budget.remaining();
    let mut spent: u128 = 0;

    for _ in 0..CHARGES {
        let cost = any_cost();

        if budget.charge(cost).is_ok() {
            spent += u128::from(budget.relevant(cost));
        }

        assert!(spent + u128::from(budget.remaining()) == u128::from(supplied));
    }

    assert!(spent <= u128::from(supplied));
}

/// The zero cost is affordable on every budget, exhausted ones included.
#[kani::proof]
fn zero_cost_is_always_affordable() {
    let mut budget = any_budget();
    let before = budget;

    assert!(budget.charge(Cost::ZERO).is_ok());
    assert!(budget == before);
}

/// Adding costs saturates in every counter and never panics.
#[kani::proof]
fn cost_addition_saturates() {
    let (a, b) = (any_cost(), any_cost());
    let sum = a.saturating_add(b);

    assert!(sum.steps >= a.steps && sum.steps >= b.steps);
    assert!(sum.evaluations >= a.evaluations && sum.evaluations >= b.evaluations);
    assert!(sum.work_units >= a.work_units && sum.work_units >= b.work_units);
    assert!(u64::from(sum.steps) == (u64::from(a.steps) + u64::from(b.steps)).min(u32::MAX as u64));
}

/// Taking from scratch memory hands out exactly the requested length and keeps the rest, or
/// reports both sizes; it never reads or writes outside the buffer.
#[kani::proof]
#[kani::unwind(9)]
fn scratch_take_partitions_the_buffer() {
    let mut buffer = [0_u8; 8];
    let provided: usize = kani::any();
    kani::assume(provided <= buffer.len());
    let len: usize = kani::any();

    match Scratch::new(&mut buffer[..provided]).take(len) {
        Ok((taken, rest)) => {
            assert!(taken.len() == len);
            assert!(rest.capacity() == provided - len);
            taken.fill(1);
            rest.into_rest().fill(2);
        }
        Err(error) => {
            assert!(len > provided);
            assert!(
                error
                    == Error::WorkspaceTooSmall {
                        required: len,
                        provided
                    }
            );
        }
    }
}
