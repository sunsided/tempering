//! The unchecked form in which an [`Explicit`] integrator is read from a checkpoint.

use femto_core::Scalar;
use serde::Deserialize;

use super::{Explicit, ExplicitScheme};

/// The fields of an [`Explicit`] integrator, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "Explicit")]
pub(super) struct ExplicitParts<S> {
    /// The scheme.
    scheme: ExplicitScheme,
    /// The time step; checked to be positive and finite.
    dt: S,
    /// Mass-proportional damping; checked not to be negative.
    damping: S,
    /// `true` once the accelerations of the state are current.
    primed: bool,
}

impl<S: Scalar> TryFrom<ExplicitParts<S>> for Explicit<S> {
    type Error = femto_core::Error;

    fn try_from(parts: ExplicitParts<S>) -> Result<Self, Self::Error> {
        let integrator = Self::new(parts.scheme, parts.dt, parts.damping)?;

        Ok(Self {
            primed: parts.primed,
            ..integrator
        })
    }
}
