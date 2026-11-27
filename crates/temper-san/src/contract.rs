//! Checks for the [`ReversibleProblem`] and [`TransactionalProblem`] contracts, meant for
//! tests of problem implementations.
//!
//! Incremental energy code is where annealing bugs hide: a delta that is off by one term
//! still "works" and silently optimizes the wrong objective. Run these checks over random
//! states and moves in a property test.
//!
//! The functions mutate the problem temporarily and leave it as they found it, provided the
//! implementation honors [`ReversibleProblem::undo`] or [`TransactionalProblem::rollback`].

use crate::{ReversibleProblem, TransactionalProblem};

/// Returns how far the evaluated delta is from the true energy difference of `mv`.
///
/// Computes `(energy(after) - energy(before)) - evaluate(mv).delta`, then undoes the move. A
/// correct implementation yields zero, or a rounding error for non-integer energies.
///
/// The check is only as strong as [`ReversibleProblem::energy`]: if that returns a cache
/// maintained by the same code as the delta, compare against an independent full
/// recomputation instead.
pub fn delta_residual<P: ReversibleProblem + ?Sized>(problem: &mut P, mv: &P::Move) -> P::Energy {
    let before = problem.energy();
    let predicted = problem.evaluate(mv).delta;

    let undo = problem.apply(mv, predicted);
    let after = problem.energy();
    problem.undo(undo);

    (after - before) - predicted
}

/// Returns `true` if applying and undoing `mv` leaves the problem equal to what it was.
///
/// Equality is the problem's own `PartialEq`, which should include every cache. This is the
/// one place where the problem is cloned; the annealer itself never needs `Clone`.
pub fn undo_restores<P>(problem: &mut P, mv: &P::Move) -> bool
where
    P: ReversibleProblem + Clone + PartialEq,
{
    let original = problem.clone();
    let delta = problem.evaluate(mv).delta;

    let undo = problem.apply(mv, delta);
    problem.undo(undo);

    *problem == original
}

/// Returns how far the delta of a trial is from the true energy difference of `mv`.
///
/// The transactional counterpart of [`delta_residual`]. Takes the energy, begins a trial,
/// commits it, takes the energy again and compares the difference with the reported delta.
/// The move stays applied, because a transactional problem has no way back after a commit:
/// run the check on a clone if the state is still needed.
///
/// For a [`ReversibleProblem`] this is equivalent to [`delta_residual`] without the undo.
pub fn trial_residual<P: TransactionalProblem + ?Sized>(
    problem: &mut P,
    mv: &P::Move,
) -> P::Energy {
    let before = problem.energy();

    let (trial, evaluation) = problem.begin(mv);
    problem.commit(mv, trial, evaluation.delta);
    let after = problem.energy();

    (after - before) - evaluation.delta
}

/// Returns `true` if beginning and rolling back a trial of `mv` leaves the problem as it was.
///
/// The transactional counterpart of [`undo_restores`]. For a [`ReversibleProblem`], whose
/// trial touches nothing, this checks that `evaluate` is pure.
pub fn rollback_restores<P>(problem: &mut P, mv: &P::Move) -> bool
where
    P: TransactionalProblem + Clone + PartialEq,
{
    let original = problem.clone();

    let (trial, _evaluation) = problem.begin(mv);
    problem.rollback(trial);

    *problem == original
}
