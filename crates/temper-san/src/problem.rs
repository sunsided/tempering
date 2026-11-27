//! The contract of a problem that knows the effect of a move before it is made.

use crate::{Energy, Evaluation};

/// An optimization problem whose state is changed by small, reversible moves.
///
/// The implementing type *is* the state. It stays with the caller, is mutated in place and is
/// never cloned by the engine.
///
/// Implement this trait when the energy change of a move can be computed on the untouched
/// state, which is the cheapest way to anneal: a rejected proposal costs one evaluation and
/// no mutation. When the change is only known after the move was made, implement
/// [`TransactionalProblem`](crate::TransactionalProblem) instead. Every `ReversibleProblem`
/// is a `TransactionalProblem` automatically, and that is the trait the
/// [`Annealer`](crate::Annealer) drives.
///
/// # Contract
///
/// For every state `s` and every move `m` that a proposal can produce for `s`:
///
/// 1. **Delta consistency.** `evaluate(s, m).delta` equals `energy(apply(s, m)) - energy(s)`,
///    up to floating-point rounding. Integer energies must agree exactly.
/// 2. **Exact undo.** `undo(apply(s, m))` restores `s` completely, including every cache the
///    problem maintains.
/// 3. **Purity.** `evaluate` does not change observable state.
///
/// The functions in [`contract`](crate::contract) check points 1 and 2 for a given state and
/// move, which makes them a natural fit for property tests.
///
/// # Which methods the engine calls
///
/// Per proposal the annealer calls [`evaluate`](Self::evaluate) once, and
/// [`apply`](Self::apply) only if the move was accepted, with the delta it just got. It does
/// not call `undo`. `undo` is part of the trait because it is what makes the contract
/// testable.
pub trait ReversibleProblem {
    /// A description of one local change, small enough to create per proposal.
    type Move;

    /// Whatever [`apply`](Self::apply) must remember to make [`undo`](Self::undo) exact.
    type Undo;

    /// The scalar type of energies. Lower is better.
    type Energy: Energy;

    /// Returns the total energy of the current state.
    ///
    /// Called once when an annealer is created and again on every
    /// [`resync`](crate::Annealer::resync), never per step. It may recompute from scratch or
    /// return a maintained total.
    fn energy(&self) -> Self::Energy;

    /// Returns the energy change `mv` would cause and the work it took to find out, without
    /// applying the move.
    ///
    /// This is the hot path. For a locally decomposable objective it should visit only the
    /// terms that `mv` affects, and report how many those were as
    /// [`Evaluation::work_units`]. A problem that does not care about work-unit budgets
    /// returns [`Evaluation::new`], or `delta.into()`.
    fn evaluate(&self, mv: &Self::Move) -> Evaluation<Self::Energy>;

    /// Applies `mv` in place and returns the token that reverts it.
    ///
    /// `delta` is the energy change [`evaluate`](Self::evaluate) reported for `mv` on the
    /// current state. A problem that maintains its own running total adds it instead of
    /// evaluating the move a second time; such a problem stores the previous total, or the
    /// delta, in the undo token. Everyone else ignores the argument.
    fn apply(&mut self, mv: &Self::Move, delta: Self::Energy) -> Self::Undo;

    /// Reverts the most recent [`apply`](Self::apply) that produced `undo`.
    ///
    /// Tokens must be consumed in reverse order of their creation.
    fn undo(&mut self, undo: Self::Undo);
}

/// A problem whose state can be copied into caller-provided storage and restored from it.
///
/// This is how the best state is kept without cloning the problem and without allocating:
/// the caller creates the storage once and hands it to
/// [`Annealer::with_checkpoint`](crate::Annealer::with_checkpoint).
///
/// [`Snapshot`](Self::Snapshot) names the storage itself, not a handle to it. The annealer
/// accepts anything that borrows it mutably, so the same implementation serves a caller who
/// passes the storage by value and one who lends a buffer:
///
/// ```
/// use temper_san::Snapshot;
///
/// /// Four cells; the whole state is the snapshot.
/// struct Cells([u8; 4]);
///
/// impl Snapshot for Cells {
///     type Snapshot = [u8; 4];
///
///     fn snapshot_into(&self, out: &mut [u8; 4]) {
///         *out = self.0;
///     }
///
///     fn restore_from(&mut self, snapshot: &[u8; 4]) {
///         self.0 = *snapshot;
///     }
/// }
/// ```
///
/// With this, `[u8; 4]` and `&mut [u8; 4]` (for example a `&'static mut` buffer of a
/// firmware) are both valid checkpoint storage. The storage may be unsized: a problem of
/// run-time size uses `type Snapshot = [T]` and is checkpointed into a `&mut [T]`.
pub trait Snapshot {
    /// The storage for one saved state, for example a fixed-size array or a slice.
    type Snapshot: ?Sized;

    /// Overwrites `out` with the current state.
    fn snapshot_into(&self, out: &mut Self::Snapshot);

    /// Replaces the current state, including all caches, with the one saved in `snapshot`.
    fn restore_from(&mut self, snapshot: &Self::Snapshot);
}
