//! The static error type shared by the tempering and femto crates.

use core::fmt;

/// Errors reported by tempering and femto solvers and their supporting contracts.
///
/// The type is `Copy`, carries no heap-allocated payload and formats without allocation, so
/// it is usable on targets without an allocator and cheap to return from hot loops.
///
/// The enum is `#[non_exhaustive]`: sibling crates will add variants as they are built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Error {
    /// A caller-provided buffer cannot hold what the operation needs.
    WorkspaceTooSmall {
        /// Number of elements the operation needs.
        required: usize,
        /// Number of elements the caller provided.
        provided: usize,
    },
    /// A charge was larger than what is left in a [`Budget`](crate::Budget).
    ///
    /// The budget is left unchanged when this is returned.
    BudgetExceeded,
    /// An energy or energy difference was NaN.
    NonFiniteEnergy,
    /// A temperature was NaN, negative or infinite.
    InvalidTemperature,
    /// A proposal reported a log-probability that cannot occur.
    ///
    /// This covers NaN, positive infinity, and a forward log-probability of negative
    /// infinity (a move that claims it could never have been proposed).
    InvalidProbability,
    /// A configuration value was outside its documented range.
    InvalidParameter,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkspaceTooSmall { required, provided } => {
                write!(
                    f,
                    "workspace too small: {required} elements required, {provided} provided"
                )
            }
            Self::BudgetExceeded => f.write_str("charge exceeds the remaining budget"),
            Self::NonFiniteEnergy => f.write_str("energy or energy difference is NaN"),
            Self::InvalidTemperature => f.write_str("temperature is NaN, negative or infinite"),
            Self::InvalidProbability => f.write_str("proposal log-probability is invalid"),
            Self::InvalidParameter => f.write_str("parameter is outside its documented range"),
        }
    }
}

impl core::error::Error for Error {}
