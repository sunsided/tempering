//! Counters describing how an annealing run has behaved so far.

/// Counts of proposals by outcome since the annealer was created.
///
/// All counters are cumulative and never reset. `accepted - uphill` is the number of
/// accepted moves that did not worsen the energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Stats {
    /// Proposals that were accepted and applied.
    pub accepted: u64,
    /// Proposals that were rejected; the state was not touched for these.
    pub rejected: u64,
    /// Accepted proposals with a strictly positive energy change.
    pub uphill: u64,
    /// Accepted proposals that produced a new best energy.
    pub new_bests: u64,
}

impl Stats {
    /// Returns the total number of proposals processed.
    #[must_use]
    pub const fn proposals(&self) -> u64 {
        self.accepted + self.rejected
    }
}
