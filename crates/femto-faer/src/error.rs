//! The error type of the adapter.

use core::fmt;

use faer::linalg::cholesky::llt::factor::LltError as PivotError;
use faer::sparse::linalg::{LltError, LuError};
use faer::sparse::{CreationError, FaerError};

/// Errors of converting to `faer` and of its sparse factorizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// An error of the finite element crates, such as a slice of the wrong length.
    Fem(femto_core::Error),
    /// The Cholesky factorization met a pivot that is zero or negative: the matrix is not
    /// positive definite. Use [`Lu`](crate::Lu), or check the boundary conditions.
    NotPositiveDefinite {
        /// Column at which the factorization stopped, in the fill-reducing order `faer`
        /// chose, not in the numbering of the degrees of freedom.
        index: usize,
    },
    /// The pattern of the matrix alone makes it singular, for example an empty row.
    StructurallySingular {
        /// Elimination step at which no pivot candidate was left.
        index: usize,
    },
    /// A solve produced an entry that is NaN or infinite: the matrix is numerically
    /// singular, or the right-hand side was not finite.
    NonFiniteSolution,
    /// The matrix has more rows or entries than `faer` can index.
    IndexOverflow,
    /// `faer` could not allocate the memory a conversion or factorization needs.
    OutOfMemory,
    /// `faer` reported a kind of failure that did not exist when this adapter was written.
    Unrecognized,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fem(inner) => inner.fmt(f),
            Self::NotPositiveDefinite { index } => {
                write!(f, "matrix is not positive definite (pivot {index})")
            }
            Self::StructurallySingular { index } => {
                write!(f, "matrix is structurally singular (step {index})")
            }
            Self::NonFiniteSolution => f.write_str("solution is not finite"),
            Self::IndexOverflow => f.write_str("matrix is too large for the index type"),
            Self::OutOfMemory => f.write_str("out of memory"),
            Self::Unrecognized => f.write_str("unrecognized faer error"),
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Fem(inner) => Some(inner),
            _ => None,
        }
    }
}

impl From<femto_core::Error> for Error {
    fn from(inner: femto_core::Error) -> Self {
        Self::Fem(inner)
    }
}

impl From<FaerError> for Error {
    fn from(inner: FaerError) -> Self {
        match inner {
            FaerError::IndexOverflow => Self::IndexOverflow,
            FaerError::OutOfMemory => Self::OutOfMemory,
            _ => Self::Unrecognized,
        }
    }
}

impl From<CreationError> for Error {
    /// An out-of-bounds index cannot come from a valid
    /// [`CsrView`](femto_solve::CsrView); it is reported as an invalid structure.
    fn from(inner: CreationError) -> Self {
        match inner {
            CreationError::Generic(inner) => inner.into(),
            CreationError::OutOfBounds { .. } => Self::Fem(femto_core::Error::InvalidStructure),
        }
    }
}

impl From<LltError> for Error {
    fn from(inner: LltError) -> Self {
        match inner {
            LltError::Numeric(PivotError::NonPositivePivot { index }) => {
                Self::NotPositiveDefinite { index }
            }
            LltError::Generic(inner) => inner.into(),
        }
    }
}

impl From<LuError> for Error {
    fn from(inner: LuError) -> Self {
        match inner {
            LuError::SymbolicSingular { index } => Self::StructurallySingular { index },
            LuError::Generic(inner) => inner.into(),
        }
    }
}
