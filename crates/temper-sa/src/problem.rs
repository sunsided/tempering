//! The contracts a problem implements to be annealed in place.

use crate::Real;

/// An optimization problem whose state is changed by small, reversible moves.
///
/// The implementing type *is* the state. It stays with the caller, is mutated in place and is
/// never cloned by the engine.
///
/// # Contract
///
/// For every state `s` and every move `m` that a proposal can produce for `s`:
///
/// 1. **Delta consistency.** `delta_energy(s, m)` equals `energy(apply(s, m)) - energy(s)`,
///    up to floating-point rounding.
/// 2. **Exact undo.** `undo(apply(s, m))` restores `s` completely, including every cache the
///    problem maintains.
/// 3. **Purity.** `delta_energy` does not change observable state.
///
/// The functions in [`contract`](crate::contract) check points 1 and 2 for a given state and
/// move, which makes them a natural fit for property tests.
///
/// # Which methods the engine calls
///
/// [`Annealer`](crate::Annealer) evaluates `delta_energy` on the untouched state and calls
/// `apply` only for accepted moves, so a rejected proposal costs one delta evaluation and no
/// mutation. It does not call `undo` itself. `undo` is part of the trait because it is what
/// makes the contract testable, and because apply-then-evaluate strategies need it.
pub trait ReversibleProblem {
    /// A description of one local change, small enough to create per proposal.
    type Move;

    /// Whatever [`apply`](Self::apply) must remember to make [`undo`](Self::undo) exact.
    type Undo;

    /// The scalar type of energies. Lower is better.
    type Energy: Real;

    /// Returns the total energy of the current state.
    ///
    /// Called once when an annealer is created and again on
    /// [`resync`](crate::Annealer::resync), never per step. It may recompute from scratch or
    /// return a maintained cache.
    fn energy(&self) -> Self::Energy;

    /// Returns the energy change `mv` would cause, without applying it.
    ///
    /// This is the hot path. For a locally decomposable objective it should visit only the
    /// terms that `mv` affects.
    fn delta_energy(&self, mv: &Self::Move) -> Self::Energy;

    /// Applies `mv` in place and returns the token that reverts it.
    fn apply(&mut self, mv: &Self::Move) -> Self::Undo;

    /// Reverts the most recent [`apply`](Self::apply) that produced `undo`.
    ///
    /// Tokens must be consumed in reverse order of their creation.
    fn undo(&mut self, undo: Self::Undo);

    /// Returns the work units charged for processing `mv`, known before evaluating it.
    ///
    /// Only [`Budget::WorkUnits`](crate::Budget::WorkUnits) reads this. A good measure is the
    /// number of energy terms [`delta_energy`](Self::delta_energy) will visit. The annealer
    /// charges at least one unit per proposal, so returning zero cannot stall a budget.
    ///
    /// The default charges one unit for every move.
    fn work_units(&self, mv: &Self::Move) -> u64 {
        let _ = mv;

        1
    }
}

/// A problem whose state can be copied into caller-provided storage and restored from it.
///
/// This is how the best state is kept without cloning the problem and without allocating:
/// the caller creates the storage once and hands it to
/// [`Annealer::with_checkpoint`](crate::Annealer::with_checkpoint).
pub trait Snapshot {
    /// The storage for one saved state, for example a fixed-size array.
    type Snapshot;

    /// Overwrites `out` with the current state.
    fn snapshot_into(&self, out: &mut Self::Snapshot);

    /// Replaces the current state, including all caches, with the one saved in `snapshot`.
    fn restore_from(&mut self, snapshot: &Self::Snapshot);
}
