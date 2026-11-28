//! Budget accounting shared by the drivers: one proposal at a time, never overdrawn.
//!
//! The drivers follow the rule of the `temper-san` annealer: a proposal costs one step,
//! one evaluation and the work units its evaluation reports. The work is known only once
//! the trial has begun, so a proposal that turns out too expensive is rolled back and kept
//! for the next call. That keeps every run independent of how it is sliced into budgets.

use temper_core::{Budget, Error, Work};
use temper_san::{Energy, Evaluation, TransactionalProblem};

/// Returns what one proposal costs if its evaluation reports `work_units`.
pub(crate) const fn proposal_cost(work_units: u64) -> Work {
    let work_units = if work_units == 0 { 1 } else { work_units };

    Work::new(1, 1, work_units)
}

/// The least a proposal can cost, checked before one is drawn.
pub(crate) const CHEAPEST: Work = proposal_cost(1);

/// An open trial whose cost fits the budget it was begun under.
pub(crate) struct Begun<P: TransactionalProblem + ?Sized> {
    /// The token that commits or rolls back the trial.
    pub(crate) trial: P::Trial,
    /// The energy change and the work it took.
    pub(crate) evaluation: Evaluation<P::Energy>,
    /// What the proposal is charged.
    pub(crate) cost: Work,
}

/// Begins a trial of `mv` if its cost fits `budget`.
///
/// Returns `Ok(None)` after rolling the trial back if the cost does not fit; the caller
/// keeps the move for its next call.
///
/// # Errors
///
/// Returns [`Error::NonFiniteEnergy`] after rolling back if the energy change is NaN.
pub(crate) fn begin<P: TransactionalProblem + ?Sized>(
    problem: &mut P,
    mv: &P::Move,
    budget: &Budget,
) -> Result<Option<Begun<P>>, Error> {
    let (trial, evaluation) = problem.begin(mv);
    let cost = proposal_cost(evaluation.work_units);

    if evaluation.delta.is_nan() {
        problem.rollback(trial);
        return Err(Error::NonFiniteEnergy);
    }

    if !budget.can_afford(cost) {
        problem.rollback(trial);
        return Ok(None);
    }

    Ok(Some(Begun {
        trial,
        evaluation,
        cost,
    }))
}

/// Reads the total energy of `problem` and refuses NaN.
///
/// # Errors
///
/// Returns [`Error::NonFiniteEnergy`] if the energy is NaN.
pub(crate) fn checked_energy<P: TransactionalProblem + ?Sized>(
    problem: &P,
) -> Result<P::Energy, Error> {
    let energy = problem.energy();

    if energy.is_nan() {
        return Err(Error::NonFiniteEnergy);
    }

    Ok(energy)
}
