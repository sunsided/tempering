//! The unchecked form in which a [`Minres`] solve is read from a checkpoint.

use crate::Scalar;
use serde::Deserialize;
use tempering_core::Work;

use super::{Minres, Phase, Recurrence};
use crate::solve::{Criteria, ResidualStats};

/// The fields of a [`Minres`] solve, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "Minres")]
pub(super) struct MinresParts<S> {
    /// When to stop; checked like [`Minres::new`] checks it.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// The scalar state of the iteration.
    recurrence: Recurrence<S>,
    /// Statistics gathered so far.
    stats: ResidualStats<S>,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> TryFrom<MinresParts<S>> for Minres<S> {
    type Error = crate::Error;

    fn try_from(parts: MinresParts<S>) -> Result<Self, Self::Error> {
        let solver = Self::new(parts.criteria)?;

        Ok(Self {
            phase: parts.phase,
            recurrence: parts.recurrence,
            stats: parts.stats,
            spent: parts.spent,
            ..solver
        })
    }
}
