//! The cooling schedule the example, its tests and its benchmark share.

use temper_sa::{Error, Geometric};

/// Temperature at the first proposal, in energy units (weighted square pixels).
///
/// Hot enough to accept a shift that grows the bounding box by a few dozen pixel rows, far
/// too cold to accept a meaningful overlap at 128 energy units per square pixel. Overlaps are
/// therefore resolved almost greedily while the layout is still free to rearrange.
pub const INITIAL_TEMPERATURE: f64 = 20_000.0;

/// Temperature at the last proposal.
///
/// Growing the bounding box by a single pixel row costs several hundred energy units, so at
/// this temperature the run has become a greedy descent.
pub const FINAL_TEMPERATURE: f64 = 10.0;

/// Returns the geometric schedule that cools from [`INITIAL_TEMPERATURE`] to
/// [`FINAL_TEMPERATURE`] over `steps` proposals.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if `steps` is zero.
pub fn cooling(steps: u64) -> Result<Geometric<f64>, Error> {
    if steps == 0 {
        return Err(Error::InvalidParameter);
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "a step count beyond 2^53 only rounds the ratio, which is then 1 anyway"
    )]
    let exponent = 1.0 / steps as f64;
    let ratio = libm::pow(FINAL_TEMPERATURE / INITIAL_TEMPERATURE, exponent);

    Geometric::new(INITIAL_TEMPERATURE, ratio)
}
