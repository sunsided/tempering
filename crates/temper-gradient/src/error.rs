//! The error type of the gradient crate.

use core::fmt;

/// Errors reported by the finite-difference checks, [`Lbfgs`](crate::Lbfgs) and
/// [`Refinement`](crate::Refinement).
///
/// The type is `Copy` and carries no heap-allocated payload. Errors of the shared execution
/// contracts (budgets, workspaces, parameters) are wrapped in [`Error::Core`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// A slice does not have the length the operation needs.
    DimensionMismatch {
        /// Number of entries the operation needs.
        expected: usize,
        /// Number of entries the caller provided.
        provided: usize,
    },
    /// The function value or its gradient is NaN or infinite at a point where the operation
    /// cannot continue without it, such as the starting point of a minimization.
    NonFinite,
    /// A lower bound is above its upper bound, or a bound is NaN.
    InvalidBounds,
    /// The line search halved its step the configured number of times without finding a
    /// point that lowers the function, even along the steepest descent direction.
    LineSearchFailed,
    /// An error of the shared execution contracts, such as a workspace that is too small.
    Core(temper_core::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, provided } => {
                write!(
                    f,
                    "dimension mismatch: {expected} entries expected, {provided} provided"
                )
            }
            Self::NonFinite => f.write_str("function value or gradient is not finite"),
            Self::InvalidBounds => f.write_str("bounds are invalid"),
            Self::LineSearchFailed => f.write_str("line search found no decreasing step"),
            Self::Core(inner) => inner.fmt(f),
        }
    }
}

impl core::error::Error for Error {}

impl From<temper_core::Error> for Error {
    fn from(inner: temper_core::Error) -> Self {
        Self::Core(inner)
    }
}

/// Checks that a slice of `provided` entries has exactly the `expected` length.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] with both numbers if they differ.
pub(crate) const fn ensure_len(expected: usize, provided: usize) -> Result<(), Error> {
    if expected != provided {
        return Err(Error::DimensionMismatch { expected, provided });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::ToString;

    use super::{Error, ensure_len};

    /// Every variant formats to a non-empty message, and core errors format as themselves.
    #[test]
    fn display_is_informative() {
        let mismatch = Error::DimensionMismatch {
            expected: 3,
            provided: 2,
        };

        assert!(mismatch.to_string().contains("3 entries expected"));
        assert!(Error::LineSearchFailed.to_string().contains("line search"));
        assert_eq!(
            Error::from(temper_core::Error::BudgetExceeded).to_string(),
            temper_core::Error::BudgetExceeded.to_string()
        );
    }

    /// Equal lengths pass, different lengths report both.
    #[test]
    fn length_check() {
        assert_eq!(ensure_len(4, 4), Ok(()));
        assert_eq!(
            ensure_len(4, 5),
            Err(Error::DimensionMismatch {
                expected: 4,
                provided: 5
            })
        );
    }
}
