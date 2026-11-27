//! The unchecked form in which a [`ConjugateGradient`] solve is read from a checkpoint.

use femto_core::Scalar;
use serde::Deserialize;
use temper_core::Work;

use super::{ConjugateGradient, Criteria, Phase, ResidualStats};

/// The fields of a [`ConjugateGradient`] solve, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "ConjugateGradient")]
pub(super) struct ConjugateGradientParts<S> {
    /// When to stop; checked like [`ConjugateGradient::new`] checks it.
    criteria: Criteria<S>,
    /// Progress of the solve across calls.
    phase: Phase,
    /// Inner product of the residual and the preconditioned residual.
    rho: S,
    /// Statistics gathered so far.
    stats: ResidualStats<S>,
    /// Work charged to budgets since the solve began.
    spent: Work,
}

impl<S: Scalar> TryFrom<ConjugateGradientParts<S>> for ConjugateGradient<S> {
    type Error = femto_core::Error;

    fn try_from(parts: ConjugateGradientParts<S>) -> Result<Self, Self::Error> {
        let solver = Self::new(parts.criteria)?;

        Ok(Self {
            phase: parts.phase,
            rho: parts.rho,
            stats: parts.stats,
            spent: parts.spent,
            ..solver
        })
    }
}
