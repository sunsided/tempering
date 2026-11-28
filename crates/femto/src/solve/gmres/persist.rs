//! The unchecked form in which a [`Gmres`] solve is read from a checkpoint.

use crate::Scalar;
use serde::Deserialize;
use tempering_core::Work;

use super::{Gmres, Phase};
use crate::solve::{Criteria, ResidualStats};

/// The fields of a [`Gmres`] solve, not yet validated.
///
/// The restart length is a property of the workspace, not of the solver: a solve restored
/// inside a cycle is checked against the workspace it continues with when
/// [`Gmres::advance`] runs.
#[derive(Deserialize)]
#[serde(rename = "Gmres")]
pub(super) struct GmresParts<S> {
    /// When to stop; checked like [`Gmres::new`] checks it.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// Statistics gathered so far.
    stats: ResidualStats<S>,
    /// Number of cycles started.
    cycles: u32,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> TryFrom<GmresParts<S>> for Gmres<S> {
    type Error = crate::Error;

    fn try_from(parts: GmresParts<S>) -> Result<Self, Self::Error> {
        let solver = Self::new(parts.criteria)?;

        Ok(Self {
            phase: parts.phase,
            stats: parts.stats,
            cycles: parts.cycles,
            spent: parts.spent,
            ..solver
        })
    }
}
