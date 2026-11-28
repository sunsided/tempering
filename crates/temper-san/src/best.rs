//! Strategies for remembering the best state seen during a run.

use core::borrow::BorrowMut;

use crate::Snapshot;

/// A hook the annealer calls whenever the current state becomes the best seen so far.
///
/// The best *energy* is always tracked by the annealer itself. A tracker decides what else to
/// keep: nothing ([`EnergyOnly`]) or a copy of the state ([`Checkpoint`]). Implement the
/// trait to do something else, such as writing the state to non-volatile memory.
pub trait BestTracker<P: ?Sized> {
    /// Records that `problem` is now in the best state seen so far.
    ///
    /// Called right after the improving move was applied, and once at construction for the
    /// initial state.
    fn record(&mut self, problem: &P);
}

/// Tracks the best energy only and keeps no copy of the state.
///
/// This is the default. It costs two comparisons per accepted move and no memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnergyOnly;

impl<P: ?Sized> BestTracker<P> for EnergyOnly {
    fn record(&mut self, _problem: &P) {}
}

/// Keeps a copy of the best state in storage the caller provided.
///
/// Every new best costs one [`Snapshot::snapshot_into`]. Early in a run new bests are
/// frequent, so the snapshot should be cheap, ideally a fixed-size copy.
///
/// `T` is whatever the caller handed over: the storage itself, or a mutable borrow of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Checkpoint<T> {
    /// The saved best state. Valid from construction on.
    snapshot: T,
}

impl<T> Checkpoint<T> {
    /// Wraps caller-provided storage. Its previous contents are overwritten.
    ///
    /// The annealer builds its checkpoint itself, see
    /// [`Annealer::with_checkpoint`](crate::Annealer::with_checkpoint). Build one directly
    /// for a driver that takes any [`BestTracker`], such as those of `temper_san::methods`.
    #[must_use]
    pub const fn new(storage: T) -> Self {
        Self { snapshot: storage }
    }

    /// Returns the storage as the caller handed it over, holding the saved best state.
    #[must_use]
    pub const fn snapshot(&self) -> &T {
        &self.snapshot
    }

    /// Returns the storage, holding the saved best state, back to the caller.
    #[must_use]
    pub fn into_snapshot(self) -> T {
        self.snapshot
    }
}

impl<P, T> BestTracker<P> for Checkpoint<T>
where
    P: Snapshot + ?Sized,
    T: BorrowMut<P::Snapshot>,
{
    fn record(&mut self, problem: &P) {
        problem.snapshot_into(self.snapshot.borrow_mut());
    }
}
