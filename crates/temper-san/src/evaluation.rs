//! What evaluating one move reports back to the annealer.

/// The energy change of a move, together with the work it took to compute it.
///
/// A problem returns one `Evaluation` per proposal. Reporting the work *with* the result,
/// instead of pricing a move up front, means a problem counts what it actually visited while
/// it computes the delta and never repeats part of the evaluation just to name a price.
///
/// # Examples
///
/// ```
/// use temper_san::Evaluation;
///
/// // A problem that does not track work charges one unit per proposal.
/// assert_eq!(Evaluation::new(-3_i32).work_units, 1);
///
/// // A problem that visited 12 energy terms says so.
/// assert_eq!(Evaluation::with_work(2.5_f64, 12).work_units, 12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Evaluation<E> {
    /// Energy after the move minus energy before it. Negative means the move improves.
    pub delta: E,
    /// Problem-defined work units this evaluation took.
    ///
    /// Only [`Budget::WorkUnits`](crate::Budget::WorkUnits) limits this number; step and
    /// evaluation budgets merely add it up in [`Progress::spent`](crate::Progress::spent).
    /// A good measure is the number of energy terms visited. The annealer charges at least
    /// one unit per proposal, so reporting zero cannot stall a budget.
    pub work_units: u64,
}

impl<E> Evaluation<E> {
    /// Creates an evaluation that is charged one work unit.
    #[must_use]
    pub const fn new(delta: E) -> Self {
        Self::with_work(delta, 1)
    }

    /// Creates an evaluation that is charged `work_units` work units.
    #[must_use]
    pub const fn with_work(delta: E, work_units: u64) -> Self {
        Self { delta, work_units }
    }
}

impl<E> From<E> for Evaluation<E> {
    /// Wraps a bare delta, charged one work unit like [`Evaluation::new`].
    fn from(delta: E) -> Self {
        Self::new(delta)
    }
}
