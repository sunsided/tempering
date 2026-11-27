//! Deterministic work budgets and the amount of work a unit of solver work takes.

use crate::Error;

/// The amount of work one indivisible unit of a solver consumed or will consume.
///
/// A solver describes each iteration with one `Work`. A [`Budget`] limits exactly one of the
/// three counters and ignores the others, so the same solver code serves callers who think in
/// iterations, in objective evaluations, or in problem-defined work units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Work {
    /// Number of solver iterations (for annealing: proposals processed).
    pub steps: u32,
    /// Number of objective or delta evaluations.
    pub evaluations: u32,
    /// Problem-defined work units, for example constraints visited or matrix-vector products.
    pub work_units: u64,
}

impl Work {
    /// No work at all. Always affordable, even with an exhausted budget.
    pub const ZERO: Self = Self::new(0, 0, 0);

    /// Creates an amount of work from its three counters.
    #[must_use]
    pub const fn new(steps: u32, evaluations: u32, work_units: u64) -> Self {
        Self {
            steps,
            evaluations,
            work_units,
        }
    }

    /// Returns the counter-wise sum of two amounts of work, saturating at the numeric bounds.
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
/// A budget is never overdrawn: [`charge`](Self::charge) refuses work that does not fit and
/// leaves the budget untouched. Solvers therefore stop *before* a unit of work that would
/// exceed the limit, not after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Budget {
    /// Limits the number of solver iterations ([`Work::steps`]).
    Steps(u32),
    /// Limits the number of objective or delta evaluations ([`Work::evaluations`]).
    Evaluations(u32),
    /// Limits problem-defined work units ([`Work::work_units`]).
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

    /// Returns the part of `work` that this budget limits.
    #[must_use]
    pub const fn relevant(&self, work: Work) -> u64 {
        match self {
            Self::Steps(_) => work.steps as u64,
            Self::Evaluations(_) => work.evaluations as u64,
            Self::WorkUnits(_) => work.work_units,
        }
    }

    /// Returns `true` if `work` fits into what is left.
    #[must_use]
    pub const fn can_afford(&self, work: Work) -> bool {
        self.relevant(work) <= self.remaining()
    }

    /// Deducts `work` from the budget.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] if `work` does not fit. The budget is unchanged in
    /// that case.
    pub const fn charge(&mut self, work: Work) -> Result<(), Error> {
        if !self.can_afford(work) {
            return Err(Error::BudgetExceeded);
        }

        match self {
            Self::Steps(left) => *left -= work.steps,
            Self::Evaluations(left) => *left -= work.evaluations,
            Self::WorkUnits(left) => *left -= work.work_units,
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Budget, Work};
    use crate::Error;

    /// An amount of work that is non-zero and different in every counter.
    const MIXED: Work = Work::new(2, 3, 5);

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

    /// Work that matches the remainder exactly is accepted and exhausts the budget.
    #[test]
    fn exact_charge_exhausts_the_budget() {
        let mut budget = Budget::Evaluations(3);

        assert!(budget.can_afford(MIXED));
        budget.charge(MIXED).unwrap();

        assert!(budget.is_exhausted());
        assert_eq!(budget.remaining(), 0);
    }

    /// No work fits into an exhausted budget.
    #[test]
    fn no_work_is_always_affordable() {
        let mut budget = Budget::Steps(0);

        assert!(budget.can_afford(Work::ZERO));
        assert!(budget.charge(Work::ZERO).is_ok());
    }

    /// Adding amounts of work saturates instead of wrapping.
    #[test]
    fn work_addition_saturates() {
        let near_max = Work::new(u32::MAX, u32::MAX - 1, u64::MAX);
        let sum = near_max.saturating_add(MIXED);

        assert_eq!(sum, Work::new(u32::MAX, u32::MAX, u64::MAX));
    }
}
