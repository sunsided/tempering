//! The protocol the annealer drives: begin a move, then commit it or roll it back.

use crate::{Energy, Evaluation, ReversibleProblem};

/// An optimization problem that tries a move and then either keeps or reverts it.
///
/// This is the trait the [`Annealer`](crate::Annealer) is written against. Every proposal
/// runs through the same three-call protocol:
///
/// ```mermaid
/// stateDiagram-v2
///     [*] --> Trying: begin(mv)
///     Trying --> [*]: commit(mv, trial, delta) if accepted
///     Trying --> [*]: rollback(trial) if rejected
/// ```
///
/// There are two ways to implement it:
///
/// - **Evaluate first.** Implement [`ReversibleProblem`]. The blanket implementation below
///   maps `begin` to [`evaluate`](ReversibleProblem::evaluate) on the untouched state,
///   `commit` to [`apply`](ReversibleProblem::apply) and `rollback` to nothing. This is the
///   fast path whenever the delta is computable without making the move.
/// - **Apply first.** Implement this trait directly: `begin` makes the move in place and
///   evaluates the result, `rollback` undoes it, `commit` has little or nothing left to do.
///   Use it when the energy change is only cheap, or only available at all, once the caches
///   reflect the move.
///
/// # Contract
///
/// For every state `s` and every move `m` that a proposal can produce for `s`:
///
/// 1. **Delta consistency.** The delta reported by `begin` equals the energy of the state
///    after `commit` minus the energy of `s`, up to floating-point rounding.
/// 2. **Exact rollback.** `begin` followed by `rollback` restores `s` completely, including
///    every cache.
/// 3. **Pairing.** The annealer finishes every `begin` with exactly one `commit` or
///    `rollback` before it returns or calls anything else on the problem. A trial never
///    stays open across calls, so the caller always sees a decided state.
///
/// The functions [`trial_residual`](crate::contract::trial_residual) and
/// [`rollback_restores`](crate::contract::rollback_restores) check points 1 and 2.
///
/// # Calling `energy` with both traits in scope
///
/// A [`ReversibleProblem`] has two methods called `energy`: its own and the one of the
/// blanket implementation. They do the same, but with both traits imported the call
/// `problem.energy()` is ambiguous. Import only the trait you implement, or write
/// `ReversibleProblem::energy(&problem)`.
///
/// # A trial can be begun twice
///
/// Under a [`Budget::WorkUnits`](crate::Budget::WorkUnits) limit the annealer only learns
/// what a proposal costs from `begin`. If it does not fit, the trial is rolled back and the
/// same move is begun again on the next call. `begin` must therefore depend on the state and
/// the move only.
pub trait TransactionalProblem {
    /// A description of one local change, small enough to create per proposal.
    type Move;

    /// What [`begin`](Self::begin) hands to [`commit`](Self::commit) or
    /// [`rollback`](Self::rollback), typically the data needed to undo the move.
    type Trial;

    /// The scalar type of energies. Lower is better.
    type Energy: Energy;

    /// Returns the total energy of the current state.
    ///
    /// Called once when an annealer is created and again on every
    /// [`resync`](crate::Annealer::resync), never while a trial is open.
    fn energy(&self) -> Self::Energy;

    /// Starts trying `mv` and reports the energy change it causes.
    ///
    /// An apply-first implementation mutates the state here.
    fn begin(&mut self, mv: &Self::Move) -> (Self::Trial, Evaluation<Self::Energy>);

    /// Makes the move of the open trial permanent.
    ///
    /// `delta` is the energy change [`begin`](Self::begin) reported, for problems that keep
    /// a running total.
    fn commit(&mut self, mv: &Self::Move, trial: Self::Trial, delta: Self::Energy);

    /// Abandons the open trial and restores the state [`begin`](Self::begin) started from.
    fn rollback(&mut self, trial: Self::Trial);
}

/// Evaluate first: the trial of a [`ReversibleProblem`] touches nothing until it commits.
impl<P: ReversibleProblem + ?Sized> TransactionalProblem for P {
    type Move = P::Move;
    type Trial = ();
    type Energy = P::Energy;

    fn energy(&self) -> Self::Energy {
        ReversibleProblem::energy(self)
    }

    fn begin(&mut self, mv: &Self::Move) -> ((), Evaluation<Self::Energy>) {
        ((), self.evaluate(mv))
    }

    fn commit(&mut self, mv: &Self::Move, (): (), delta: Self::Energy) {
        // The undo token is not needed: the decision was made before touching the state.
        let _undo = self.apply(mv, delta);
    }

    fn rollback(&mut self, (): ()) {}
}
