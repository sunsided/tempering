//! Interoperability with the budgets of the planning-and-search crates (`search-core`).
//!
//! Both families stop a solver early and resume it later, but they model the limit from
//! opposite ends:
//!
//! | | `tempering-core` | `search-core` |
//! |---|---|---|
//! | Budget | the enum [`Budget`]: what is *left* of one counter | the trait [`search_core::Budget<T>`]: a predicate over what was *done* |
//! | Counters | the fixed [`Work`] (steps, evaluations, work units) | the algorithm's own statistics type `T` |
//! | Passed | by `&mut`, decremented, the remainder is handed on | by value, the counters restart from zero in each call |
//! | Check | a unit of work is refused if it does not fit: never overdrawn | asked before each unit of work: stops once the limit is reached |
//! | Outcome | [`Progress`] with a [`StopReason`] | `Status` |
//!
//! This module converts in both directions:
//!
//! - **A [`Budget`] is a `search_core::Budget<Work>`.** Hand `Budget::Steps(500)` to a search
//!   that reports its work as a [`Work`], and it stops after 500 steps.
//! - **[`advance_under`] runs a solver of this family under any `search_core::Budget<Work>`**,
//!   for example a closure or a wall-clock deadline written for the search crates.
//! - **A [`StopReason`] converts into a `Status`.**
//!
//! ```mermaid
//! flowchart LR
//!     tb["tempering_core::Budget"] -->|"impl search_core::Budget&lt;Work&gt;"| sb["search_core::Budget&lt;Work&gt;"]
//!     sb -->|advance_under, one unit per check| solver["solver.advance(&mut Budget)"]
//!     solver -->|"Progress.stop.into()"| status["search_core::Status"]
//! ```
//!
//! # Where the two models differ in effect
//!
//! With one counter per unit of work (steps, evaluations) both models stop at the same
//! point. They differ for work units, where one unit of solver work has a variable price:
//! a [`Budget`] passed to a solver directly is never overdrawn, while a predicate that is
//! asked *before* each unit lets the last unit run over the limit by up to its own price
//! minus one.

use search_core::Status;

use crate::{Budget, Progress, StopReason, Work};

impl search_core::Budget<Work> for Budget {
    /// Returns `true` once the counter this budget limits has reached the limit.
    ///
    /// The budget is read as the allowance of one call, which is the `search-core`
    /// convention: `spent` starts from zero in every start or resume call, and the budget
    /// itself is not decremented.
    ///
    /// # Examples
    ///
    /// ```
    /// use search_core::Budget as _;
    /// use tempering_core::{Budget, Work};
    ///
    /// let mut budget = Budget::Evaluations(3);
    ///
    /// assert!(!budget.exhausted(&Work::new(9, 2, 40)));
    /// assert!(budget.exhausted(&Work::new(9, 3, 40)));
    /// ```
    fn exhausted(&mut self, spent: &Work) -> bool {
        self.relevant(*spent) >= self.remaining()
    }
}

impl From<StopReason> for Status {
    /// Maps a budget stop to [`Status::OutOfBudget`] and every final stop to
    /// [`Status::Finished`].
    fn from(stop: StopReason) -> Self {
        if stop.is_resumable() {
            Self::OutOfBudget
        } else {
            Self::Finished
        }
    }
}

/// Runs a budgeted solver under a `search-core` budget, one `unit` of work per check.
///
/// `slice` is one call of the solver, typically `|budget| solver.advance(.., budget)`. It is
/// called with a fresh copy of `unit` each time, after `budget` was asked whether the work
/// done so far in this call allows another unit. The usual `unit` is `Budget::Steps(1)`:
/// the budget is then asked before every step, which is the `search-core` contract, so a
/// limit of `n` steps stops after exactly `n` steps. A larger unit asks less often and stops
/// within one unit of the limit.
///
/// The returned [`Progress::spent`] is the work of this call. Its stop reason is that of the
/// solver if the solver finished, and [`StopReason::BudgetExhausted`] otherwise. When
/// `budget` is exhausted, the solver is asked once more with an empty budget, which costs no
/// work and tells a finished run from a paused one: resuming a finished run reports that it
/// is finished, whatever the budget says.
///
/// A solver that makes no progress on a whole `unit` (a work-unit allowance smaller than its
/// next unit of work) ends the call as paused instead of spinning.
///
/// # Errors
///
/// Returns the first error of `slice`. Work done before it stays done, as with the solver
/// itself.
///
/// # Examples
///
/// ```
/// use tempering_core::search::advance_under;
/// use tempering_core::{Budget, Work, Error, Progress, StopReason};
///
/// /// A solver that counts down, one step per unit of the counter.
/// struct Countdown(u32);
///
/// impl Countdown {
///     /// Takes as many steps as `budget` allows.
///     fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
///         let mut spent = Work::ZERO;
///         let step = Work::new(1, 0, 1);
///
///         while self.0 > 0 {
///             if budget.charge(step).is_err() {
///                 return Ok(Progress::new(spent, StopReason::BudgetExhausted));
///             }
///
///             self.0 -= 1;
///             spent = spent.saturating_add(step);
///         }
///
///         Ok(Progress::new(spent, StopReason::Completed))
///     }
/// }
///
/// let mut solver = Countdown(5);
///
/// // Any `search_core::Budget<Work>` works: here a closure.
/// let per_frame = |spent: &Work| spent.steps >= 3;
/// let progress = advance_under(per_frame, Budget::Steps(1), |unit| solver.advance(unit))?;
/// assert_eq!((progress.spent.steps, progress.stop), (3, StopReason::BudgetExhausted));
///
/// let progress = advance_under(per_frame, Budget::Steps(1), |unit| solver.advance(unit))?;
/// assert_eq!((progress.spent.steps, progress.stop), (2, StopReason::Completed));
/// # Ok::<(), Error>(())
/// ```
pub fn advance_under<B, E>(
    mut budget: B,
    unit: Budget,
    mut slice: impl FnMut(&mut Budget) -> Result<Progress, E>,
) -> Result<Progress, E>
where
    B: search_core::Budget<Work>,
{
    let mut spent = Work::ZERO;

    loop {
        if budget.exhausted(&spent) {
            let probe = slice(&mut emptied(unit))?;

            return Ok(Progress::new(spent.saturating_add(probe.spent), probe.stop));
        }

        let mut allowance = unit;
        let progress = slice(&mut allowance)?;
        spent = spent.saturating_add(progress.spent);

        if progress.is_finished() || progress.spent == Work::ZERO {
            return Ok(Progress::new(spent, progress.stop));
        }
    }
}

/// Returns a budget of the same kind as `budget` with nothing left.
const fn emptied(budget: Budget) -> Budget {
    match budget {
        Budget::Steps(_) => Budget::Steps(0),
        Budget::Evaluations(_) => Budget::Evaluations(0),
        Budget::WorkUnits(_) => Budget::WorkUnits(0),
    }
}

#[cfg(test)]
mod tests {
    use search_core::{Budget as _, Status, Unlimited};

    use super::advance_under;
    use crate::{Budget, Error, Progress, StopReason, Work};

    /// A solver with `left` steps to go; step `i` costs `i % 3 + 1` work units.
    struct Stairs {
        /// Steps that remain.
        left: u32,
        /// Steps taken so far, over all calls.
        taken: u32,
    }

    impl Stairs {
        /// Creates a solver with `left` steps to go.
        const fn new(left: u32) -> Self {
            Self { left, taken: 0 }
        }

        /// Takes steps until the run ends or the next step does not fit into `budget`.
        #[expect(
            clippy::unnecessary_wraps,
            reason = "has the signature of a real solver call, which can fail"
        )]
        fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
            let mut spent = Work::ZERO;

            while self.left > 0 {
                let step = Work::new(1, 1, u64::from(self.taken % 3) + 1);

                if budget.charge(step).is_err() {
                    return Ok(Progress::new(spent, StopReason::BudgetExhausted));
                }

                self.left -= 1;
                self.taken += 1;
                spent = spent.saturating_add(step);
            }

            Ok(Progress::new(spent, StopReason::Completed))
        }
    }

    /// Each variant compares its own counter with its limit and ignores the others.
    #[test]
    fn a_budget_is_exhausted_by_its_own_counter_only() {
        let spent = Work::new(2, 3, 5);

        assert!(Budget::Steps(2).exhausted(&spent));
        assert!(!Budget::Steps(3).exhausted(&spent));
        assert!(Budget::Evaluations(3).exhausted(&spent));
        assert!(!Budget::Evaluations(4).exhausted(&spent));
        assert!(Budget::WorkUnits(5).exhausted(&spent));
        assert!(!Budget::WorkUnits(6).exhausted(&spent));
        assert!(Budget::Steps(0).exhausted(&Work::ZERO));
    }

    /// Only a budget stop is `OutOfBudget`.
    #[test]
    fn stop_reasons_map_to_statuses() {
        assert_eq!(
            Status::from(StopReason::BudgetExhausted),
            Status::OutOfBudget
        );
        assert_eq!(Status::from(StopReason::Completed), Status::Finished);
        assert_eq!(Status::from(StopReason::Converged), Status::Finished);
    }

    /// A step limit as a `search-core` budget stops after exactly that many steps, and the
    /// slices add up to the run without a limit.
    #[test]
    fn a_limit_of_n_steps_stops_after_exactly_n_steps() -> Result<(), Error> {
        let mut solver = Stairs::new(10);
        let mut stops = [StopReason::Converged; 4];

        for stop in &mut stops {
            let progress =
                advance_under(Budget::Steps(3), Budget::Steps(1), |b| solver.advance(b))?;
            *stop = progress.stop;

            assert!(progress.spent.steps == 3 || solver.left == 0);
        }

        assert_eq!(solver.taken, 10);
        assert_eq!(stops[2], StopReason::BudgetExhausted);
        assert_eq!(stops[3], StopReason::Completed);

        Ok(())
    }

    /// An exhausted budget does no work, and still tells a finished run from a paused one.
    #[test]
    fn an_exhausted_budget_reports_whether_the_run_is_finished() -> Result<(), Error> {
        let mut paused = Stairs::new(2);
        let mut finished = Stairs::new(0);
        let none = |_: &Work| true;

        let progress = advance_under(none, Budget::Steps(1), |b| paused.advance(b))?;
        assert_eq!(
            progress,
            Progress::new(Work::ZERO, StopReason::BudgetExhausted)
        );
        assert_eq!(paused.taken, 0);

        let progress = advance_under(none, Budget::Steps(1), |b| finished.advance(b))?;
        assert_eq!(progress.stop, StopReason::Completed);

        Ok(())
    }

    /// `Unlimited` runs to the end, and a predicate on work units may overshoot by less than
    /// the price of the last step.
    #[test]
    fn work_unit_predicates_overshoot_by_less_than_one_step() -> Result<(), Error> {
        let mut solver = Stairs::new(9);
        let progress = advance_under(Unlimited, Budget::Steps(1), |b| solver.advance(b))?;
        assert_eq!(progress.stop, StopReason::Completed);
        assert_eq!(progress.spent, Work::new(9, 9, 18));

        // Prices 1, 2, 3, 1, ...: the limit of 4 is first reached at 6.
        let mut solver = Stairs::new(9);
        let progress = advance_under(Budget::WorkUnits(4), Budget::Steps(1), |b| {
            solver.advance(b)
        })?;
        assert_eq!(progress.spent.work_units, 6);

        // The same limit handed to the solver directly is never overdrawn.
        let mut solver = Stairs::new(9);
        let progress = solver.advance(&mut Budget::WorkUnits(4))?;
        assert_eq!(progress.spent.work_units, 3);

        Ok(())
    }

    /// A unit that can never pay for the next step ends the call instead of spinning.
    #[test]
    fn a_unit_too_small_for_one_step_pauses() -> Result<(), Error> {
        let mut solver = Stairs::new(5);
        solver.taken = 2;

        let progress = advance_under(Unlimited, Budget::WorkUnits(2), |b| solver.advance(b))?;

        assert_eq!(
            progress,
            Progress::new(Work::ZERO, StopReason::BudgetExhausted)
        );

        Ok(())
    }
}
