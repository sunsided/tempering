//! The error type of the example.

use core::fmt;

/// What can go wrong while evaluating or annealing a bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The annealer rejected a setting or met a value it cannot work with.
    Anneal(tempering::Error),
    /// The finite element solve failed, for example because a buffer has the wrong size.
    Fem(femto::Error),
    /// The stiffness solve ran into its iteration limit before reaching its tolerance.
    NotConverged,
    /// The gradient refinement of the joint positions failed.
    Refine(tempering_core::gradient::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Anneal(inner) => write!(f, "annealing failed: {inner}"),
            Self::Fem(inner) => write!(f, "stiffness solve failed: {inner}"),
            Self::NotConverged => f.write_str("stiffness solve did not converge"),
            Self::Refine(inner) => write!(f, "joint refinement failed: {inner}"),
        }
    }
}

impl core::error::Error for Error {}

impl From<tempering::Error> for Error {
    fn from(inner: tempering::Error) -> Self {
        Self::Anneal(inner)
    }
}

impl From<femto::Error> for Error {
    fn from(inner: femto::Error) -> Self {
        Self::Fem(inner)
    }
}

impl From<tempering_core::gradient::Error> for Error {
    fn from(inner: tempering_core::gradient::Error) -> Self {
        Self::Refine(inner)
    }
}
