//! The unchecked form in which a [`Newton`] solve is read from a checkpoint.

use femto_core::Scalar;
use femto_solve::ConjugateGradient;
use serde::Deserialize;

use super::{Newton, NewtonConfig, NewtonStats, Phase};

/// The fields of a [`Newton`] solve, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "Newton", bound(deserialize = "S: Scalar + Deserialize<'de>"))]
pub(super) struct NewtonParts<S> {
    /// Parameters of the solve; checked like [`Newton::new`] checks them.
    config: NewtonConfig<S>,
    /// Progress across calls.
    phase: Phase<S>,
    /// The inner linear solver, validated by its own checkpoint form.
    linear: ConjugateGradient<S>,
    /// Statistics gathered so far.
    stats: NewtonStats<S>,
}

impl<S: Scalar> TryFrom<NewtonParts<S>> for Newton<S> {
    type Error = femto_core::Error;

    fn try_from(parts: NewtonParts<S>) -> Result<Self, Self::Error> {
        let solver = Self::new(parts.config)?;

        Ok(Self {
            phase: parts.phase,
            linear: parts.linear,
            stats: parts.stats,
            ..solver
        })
    }
}
