//! The unchecked form in which an [`Integrator`] is read from a checkpoint.

use crate::Scalar;
use serde::Deserialize;

use super::{Integrator, Scheme};
use crate::dynamics::Newton;

/// The fields of an [`Integrator`], not yet validated.
#[derive(Deserialize)]
#[serde(
    rename = "Integrator",
    bound(deserialize = "S: Scalar + Deserialize<'de>")
)]
pub(super) struct IntegratorParts<S> {
    /// The scheme; checked like [`Integrator::new`] checks it.
    scheme: Scheme<S>,
    /// The time step; checked to be positive and finite.
    dt: S,
    /// Mass-proportional damping; checked not to be negative.
    damping: S,
    /// The nonlinear solver of the current step, validated by its own checkpoint form.
    newton: Newton<S>,
    /// `true` while a step is in progress.
    stepping: bool,
}

impl<S: Scalar> TryFrom<IntegratorParts<S>> for Integrator<S> {
    type Error = crate::Error;

    fn try_from(parts: IntegratorParts<S>) -> Result<Self, Self::Error> {
        let integrator = Self::new(
            parts.scheme,
            parts.dt,
            parts.damping,
            *parts.newton.config(),
        )?;

        Ok(Self {
            newton: parts.newton,
            stepping: parts.stepping,
            ..integrator
        })
    }
}
