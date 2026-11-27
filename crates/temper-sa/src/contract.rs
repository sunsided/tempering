//! Checks for the [`ReversibleProblem`] contract, meant for tests of problem implementations.
//!
//! Incremental energy code is where annealing bugs hide: a delta that is off by one term
//! still "works" and silently optimizes the wrong objective. Run these checks over random
//! states and moves in a property test.
//!
//! The functions mutate the problem temporarily and leave it as they found it, provided the
//! implementation honors [`ReversibleProblem::undo`].

use crate::ReversibleProblem;

/// Returns how far `delta_energy` is from the true energy difference of `mv`.
///
/// Computes `(energy(after) - energy(before)) - delta_energy(mv)`, then undoes the move. A
/// correct implementation yields zero, or a rounding error for non-integer energies.
///
/// The check is only as strong as [`ReversibleProblem::energy`]: if that returns a cache
/// maintained by the same code as the delta, compare against an independent full
/// recomputation instead.
pub fn delta_residual<P: ReversibleProblem + ?Sized>(problem: &mut P, mv: &P::Move) -> P::Energy {
    let before = problem.energy();
    let predicted = problem.delta_energy(mv);

    let undo = problem.apply(mv);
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

    let undo = problem.apply(mv);
    problem.undo(undo);

    *problem == original
}
