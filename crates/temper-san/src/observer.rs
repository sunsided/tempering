//! Observers: watching a run proposal by proposal, without allocation.

use crate::{Energy, StepReport};

/// A sink for the per-proposal reports of [`Annealer::advance_with`](crate::Annealer::advance_with).
///
/// The annealer calls [`observe`](Self::observe) once for every decided proposal, in order,
/// with the same [`StepReport`] that [`Annealer::step`](crate::Annealer::step) returns. An
/// observer cannot influence the run: it sees a shared reference and the annealer draws no
/// random numbers on its behalf, so observed and unobserved runs take the same path.
///
/// There are three ways to observe:
///
/// - a closure `FnMut(&StepReport<E>)`, for a callback,
/// - a [`Recorder`], which stores reports in a caller-provided slice,
/// - an implementation of this trait, for anything with state, such as a histogram or a
///   writer to a serial port.
///
/// # Examples
///
/// ```
/// use temper_san::{Observer, StepReport};
///
/// /// Counts accepted moves that worsened the energy.
/// #[derive(Default)]
/// struct Uphill(u32);
///
/// impl Observer<f32> for Uphill {
///     fn observe(&mut self, report: &StepReport<f32>) {
///         if report.accepted && report.delta > 0.0 {
///             self.0 += 1;
///         }
///     }
/// }
/// ```
pub trait Observer<E: Energy> {
    /// Receives the report of one decided proposal.
    fn observe(&mut self, report: &StepReport<E>);
}

impl<E: Energy, F: FnMut(&StepReport<E>)> Observer<E> for F {
    fn observe(&mut self, report: &StepReport<E>) {
        self(report);
    }
}

/// The observer that ignores everything; what [`Annealer::advance`](crate::Annealer::advance)
/// uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Unobserved;

impl<E: Energy> Observer<E> for Unobserved {
    fn observe(&mut self, _report: &StepReport<E>) {}
}

/// Stores step reports in a slice the caller provides.
///
/// The recorder keeps the first reports it sees until the slice is full and counts the
/// rest as [`dropped`](Self::dropped). Nothing is allocated; the capacity is the length of
/// the slice. Use it to capture a trace for a replay fixture or to inspect the first steps
/// of a run on a target without a console.
///
/// # Examples
///
/// ```
/// use temper_san::{Observer, Recorder, StepReport};
///
/// let blank = StepReport {
///     step: 0,
///     temperature: 0.0_f32,
///     delta: 0.0_f32,
///     accepted: false,
///     new_best: false,
///     energy: 0.0,
///     work_units: 1,
/// };
/// let mut storage = [blank; 2];
/// let mut recorder = Recorder::new(&mut storage);
///
/// for step in 0..3 {
///     recorder.observe(&StepReport { step, ..blank });
/// }
///
/// assert_eq!(recorder.reports().len(), 2);
/// assert_eq!(recorder.reports()[1].step, 1);
/// assert_eq!(recorder.dropped(), 1);
/// ```
pub struct Recorder<'a, E: Energy> {
    /// Caller-provided storage; the first `len` entries are recorded reports.
    storage: &'a mut [StepReport<E>],
    /// Number of reports recorded. At most the length of `storage`.
    len: usize,
    /// Number of reports that arrived after the storage was full.
    dropped: u64,
}

impl<'a, E: Energy> Recorder<'a, E> {
    /// Creates an empty recorder over `storage`. The previous contents are never read.
    #[must_use]
    pub const fn new(storage: &'a mut [StepReport<E>]) -> Self {
        Self {
            storage,
            len: 0,
            dropped: 0,
        }
    }

    /// Returns the recorded reports, oldest first.
    #[must_use]
    pub fn reports(&self) -> &[StepReport<E>] {
        self.storage.get(..self.len).unwrap_or(&[])
    }

    /// Returns how many reports did not fit and were discarded.
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Returns `true` once the storage is full.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.len >= self.storage.len()
    }

    /// Forgets all recorded reports and the dropped count, keeping the storage.
    pub const fn clear(&mut self) {
        self.len = 0;
        self.dropped = 0;
    }
}

impl<E: Energy> Observer<E> for Recorder<'_, E> {
    fn observe(&mut self, report: &StepReport<E>) {
        match self.storage.get_mut(self.len) {
            Some(slot) => {
                *slot = *report;
                self.len += 1;
            }
            None => self.dropped = self.dropped.saturating_add(1),
        }
    }
}
