//! Deterministic work budgets and the cost of a unit of solver work.

use crate::Error;

/// The amount of work one indivisible unit of a solver consumed or will consume.
///
/// A solver describes each iteration with one `Cost`. A [`Budget`] limits exactly one of the
/// three counters and ignores the others, so the same solver code serves callers who think in
/// iterations, in objective evaluations, or in problem-defined work units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Cost {
    /// Number of solver iterations (for annealing: proposals processed).
    pub steps: u32,
    /// Number of objective or delta evaluations.
    pub evaluations: u32,
    /// Problem-defined work units, for example constraints visited or matrix-vector products.
    pub work_units: u64,
}

impl Cost {
    /// A cost of nothing. Always affordable, even with an exhausted budget.
    pub const ZERO: Self = Self::new(0, 0, 0);

    /// Creates a cost from its three counters.
    #[must_use]
    pub const fn new(steps: u32, evaluations: u32, work_units: u64) -> Self {
        Self {
            steps,
            evaluations,
            work_units,
        }
    }

    /// Returns the counter-wise sum of two costs, saturating at the numeric bounds.
    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            steps: self.steps.saturating_add(other.steps),
            evaluations: self.evaluations.saturating_add(other.evaluations),
            work_units: self.work_units.saturating_add(other.work_units),
        }
    }
}

/// A deterministic limit on the work a single solver call may perform.
///
/// The value held by each variant is what is *left*. Solvers take `&mut Budget` and decrement
/// it, so a caller can hand the same budget to several solvers in one frame and read back the
/// remainder afterwards.
///
/// A budget is never overdrawn: [`charge`](Self::charge) refuses a cost that does not fit and
/// leaves the budget untouched. Solvers therefore stop *before* a unit of work that would
/// exceed the limit, not after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Budget {
    /// Limits the number of solver iterations ([`Cost::steps`]).
    Steps(u32),
    /// Limits the number of objective or delta evaluations ([`Cost::evaluations`]).
    Evaluations(u32),
    /// Limits problem-defined work units ([`Cost::work_units`]).
    WorkUnits(u64),
}

impl Budget {
    /// Returns how many units of the limited counter are left.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        match *self {
            Self::Steps(left) | Self::Evaluations(left) => left as u64,
            Self::WorkUnits(left) => left,
        }
    }

    /// Returns `true` if nothing is left in the limited counter.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.remaining() == 0
    }

    /// Returns the part of `cost` that this budget limits.
    #[must_use]
    pub const fn relevant(&self, cost: Cost) -> u64 {
        match self {
            Self::Steps(_) => cost.steps as u64,
            Self::Evaluations(_) => cost.evaluations as u64,
            Self::WorkUnits(_) => cost.work_units,
        }
    }

    /// Returns `true` if `cost` fits into what is left.
    #[must_use]
    pub const fn can_afford(&self, cost: Cost) -> bool {
        self.relevant(cost) <= self.remaining()
    }

    /// Deducts `cost` from the budget.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `cost` does not fit. The budget is unchanged in
    /// that case.
    pub const fn charge(&mut self, cost: Cost) -> Result<(), Error> {
        if !self.can_afford(cost) {
            return Err(Error::BudgetExceeded);
        }

        match self {
            Self::Steps(left) => *left -= cost.steps,
            Self::Evaluations(left) => *left -= cost.evaluations,
            Self::WorkUnits(left) => *left -= cost.work_units,
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Budget, Cost};
    use crate::Error;

    /// A cost that is non-zero and different in every counter.
    const MIXED: Cost = Cost::new(2, 3, 5);

    /// Each variant deducts only the counter it limits.
    #[test]
    fn charge_deducts_only_the_limited_counter() {
        let mut steps = Budget::Steps(10);
        let mut evaluations = Budget::Evaluations(10);
        let mut work = Budget::WorkUnits(10);

        steps.charge(MIXED).unwrap();
        evaluations.charge(MIXED).unwrap();
        work.charge(MIXED).unwrap();

        assert_eq!(steps, Budget::Steps(8));
        assert_eq!(evaluations, Budget::Evaluations(7));
        assert_eq!(work, Budget::WorkUnits(5));
    }

    /// A refused charge reports the error and leaves the budget as it was.
    #[test]
    fn refused_charge_leaves_budget_unchanged() {
        let mut budget = Budget::WorkUnits(4);

        assert_eq!(budget.charge(MIXED), Err(Error::BudgetExceeded));
        assert_eq!(budget, Budget::WorkUnits(4));
        assert!(!budget.is_exhausted());
    }

    /// A cost that matches the remainder exactly is accepted and exhausts the budget.
    #[test]
    fn exact_charge_exhausts_the_budget() {
        let mut budget = Budget::Evaluations(3);

        assert!(budget.can_afford(MIXED));
        budget.charge(MIXED).unwrap();

        assert!(budget.is_exhausted());
        assert_eq!(budget.remaining(), 0);
    }

    /// The zero cost fits into an exhausted budget.
    #[test]
    fn zero_cost_is_always_affordable() {
        let mut budget = Budget::Steps(0);

        assert!(budget.can_afford(Cost::ZERO));
        assert!(budget.charge(Cost::ZERO).is_ok());
    }

    /// Adding costs saturates instead of wrapping.
    #[test]
    fn cost_addition_saturates() {
        let near_max = Cost::new(u32::MAX, u32::MAX - 1, u64::MAX);
        let sum = near_max.saturating_add(MIXED);

        assert_eq!(sum, Cost::new(u32::MAX, u32::MAX, u64::MAX));
    }
}
