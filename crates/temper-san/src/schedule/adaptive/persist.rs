//! The unchecked form in which a [`LamSwartz`] schedule is read from a checkpoint.

use serde::Deserialize;

use super::LamSwartz;
use crate::{Error, Real};

/// The fields of a [`LamSwartz`] schedule in the middle of a run, not yet validated.
#[derive(Deserialize)]
#[serde(rename = "LamSwartz")]
pub(super) struct LamSwartzParts<S> {
    /// The current temperature.
    temperature: S,
    /// Number of steps the target profile is stretched over.
    total_steps: u64,
    /// Exponentially smoothed acceptance rate.
    rate: S,
    /// Factor applied to the temperature per decision.
    cooling: S,
    /// Weight of the newest decision in the smoothed rate.
    smoothing: S,
}

impl<S: Real> LamSwartzParts<S> {
    /// Returns `true` if the fields satisfy the invariants of [`LamSwartz`].
    ///
    /// The temperature is finite and positive, the run has at least one step, the rate is a
    /// rate, and both factors lie where [`LamSwartz::with_response`] can put them: the
    /// cooling factor in `[1/2, 1)`, the smoothing weight in `(0, 1]`.
    fn is_valid(&self) -> bool {
        let half = S::ONE / (S::ONE + S::ONE);
        let temperature_ok = self.temperature.is_finite() && self.temperature > S::ZERO;
        let rate_ok = self.rate >= S::ZERO && self.rate <= S::ONE;
        let cooling_ok = self.cooling >= half && self.cooling < S::ONE;
        let smoothing_ok = self.smoothing > S::ZERO && self.smoothing <= S::ONE;

        temperature_ok && self.total_steps != 0 && rate_ok && cooling_ok && smoothing_ok
    }
}

impl<S: Real> TryFrom<LamSwartzParts<S>> for LamSwartz<S> {
    type Error = Error;

    fn try_from(parts: LamSwartzParts<S>) -> Result<Self, Error> {
        if !parts.is_valid() {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            temperature: parts.temperature,
            total_steps: parts.total_steps,
            rate: parts.rate,
            cooling: parts.cooling,
            smoothing: parts.smoothing,
        })
    }
}
