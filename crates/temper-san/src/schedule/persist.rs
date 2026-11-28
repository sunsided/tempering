//! The unchecked forms in which schedules are read from a checkpoint.
//!
//! Each form is turned into its schedule by the schedule's constructor, so a checkpoint
//! cannot produce a schedule the constructor would have refused.

use serde::Deserialize;

use crate::{Error, FixedGeometric, FixedTemperature, Geometric, Logarithmic, Real};

/// The fields of a [`Geometric`] schedule, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "Geometric")]
pub(super) struct GeometricParts<S> {
    /// See [`Geometric::initial`].
    initial: S,
    /// See [`Geometric::ratio`].
    ratio: S,
}

impl<S: Real> TryFrom<GeometricParts<S>> for Geometric<S> {
    type Error = Error;

    fn try_from(parts: GeometricParts<S>) -> Result<Self, Error> {
        Self::new(parts.initial, parts.ratio)
    }
}

/// The fields of a [`Logarithmic`] schedule, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "Logarithmic")]
pub(super) struct LogarithmicParts<S> {
    /// Numerator of the schedule.
    scale: S,
}

impl<S: Real> TryFrom<LogarithmicParts<S>> for Logarithmic<S> {
    type Error = Error;

    fn try_from(parts: LogarithmicParts<S>) -> Result<Self, Error> {
        Self::new(parts.scale)
    }
}

/// The fields of a [`FixedGeometric`] schedule, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "FixedGeometric")]
pub(super) struct FixedGeometricParts {
    /// Temperature at step zero.
    initial: FixedTemperature,
    /// Factor applied per step, as `ratio · 2^32`.
    ratio: u32,
}

impl TryFrom<FixedGeometricParts> for FixedGeometric {
    type Error = Error;

    fn try_from(parts: FixedGeometricParts) -> Result<Self, Error> {
        Self::new(parts.initial, parts.ratio)
    }
}
