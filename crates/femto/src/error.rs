//! The error type of the finite element crates.

use core::fmt;

/// Errors reported by the finite element kernels, operators and solvers.
///
/// The type is `Copy` and carries no heap-allocated payload. Errors of the shared execution
/// contracts (budgets, workspaces) are wrapped in [`Error::Core`].
///
/// The enum is `#[non_exhaustive]`: the solver and dynamics crates add variants as they grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Error {
    /// The vertices of a cell span no volume, or a coordinate is not finite.
    ///
    /// See [`element`](crate::element) for the exact criterion.
    DegenerateElement,
    /// A slice does not have the length the operation needs.
    DimensionMismatch {
        /// Number of entries the operation needs.
        expected: usize,
        /// Number of entries the caller provided.
        provided: usize,
    },
    /// A deformed element has a deformation gradient with a determinant that is zero,
    /// negative or not finite, and the material in use cannot evaluate such a state.
    InvertedElement,
    /// Material parameters are not finite or outside the range in which the material is
    /// stable.
    InvalidMaterial,
    /// A node or row index points outside the data it refers to, or a sparse structure is
    /// inconsistent.
    InvalidStructure,
    /// An operator that must be symmetric positive definite produced a direction of zero or
    /// negative curvature, or a non-finite number.
    NotPositiveDefinite,
    /// A nonlinear solve could not find a step that reduces its merit function.
    LineSearchFailed,
    /// An error of the shared execution contracts, such as a workspace that is too small.
    Core(tempering_core::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegenerateElement => f.write_str("element is degenerate"),
            Self::DimensionMismatch { expected, provided } => {
                write!(
                    f,
                    "dimension mismatch: {expected} entries expected, {provided} provided"
                )
            }
            Self::InvertedElement => f.write_str("element is inverted"),
            Self::InvalidMaterial => f.write_str("material parameters are invalid"),
            Self::InvalidStructure => f.write_str("index or sparse structure is invalid"),
            Self::NotPositiveDefinite => f.write_str("operator is not positive definite"),
            Self::LineSearchFailed => f.write_str("line search found no decreasing step"),
            Self::Core(inner) => inner.fmt(f),
        }
    }
}

impl core::error::Error for Error {}

impl From<tempering_core::Error> for Error {
    fn from(inner: tempering_core::Error) -> Self {
        Self::Core(inner)
    }
}

/// Checks that a slice of `provided` entries has exactly the `expected` length.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] with both numbers if they differ.
pub const fn ensure_len(expected: usize, provided: usize) -> Result<(), Error> {
    if expected != provided {
        return Err(Error::DimensionMismatch { expected, provided });
    }

    Ok(())
}
