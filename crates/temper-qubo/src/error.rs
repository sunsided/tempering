//! The error of the samplers.

use core::fmt;

/// The error when a sampler cannot start or continue a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SampleError {
    /// `resume` was called before any `sample` call.
    NothingToResume,
    /// The annealing engine refused the run or a step of it.
    ///
    /// With integer coefficients this is a temperature of the model's range that has no
    /// fixed-point representation ([`temper_san::Error::InvalidTemperature`]), which needs
    /// coefficients of about 10¹⁴ and more. With floating-point coefficients it is also a
    /// NaN energy ([`temper_san::Error::NonFiniteEnergy`]).
    Engine(temper_san::Error),
    /// The groups of the sampler name a variable the model does not have.
    Groups(GroupOutOfRange),
}

/// The error when a group names a variable the model does not have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupOutOfRange {
    /// The variable that is out of range.
    pub variable: usize,
    /// The number of variables of the model.
    pub variables: usize,
}

impl fmt::Display for GroupOutOfRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a group names variable {}, but the model has {} variables",
            self.variable, self.variables
        )
    }
}

impl core::error::Error for GroupOutOfRange {}

impl From<GroupOutOfRange> for SampleError {
    fn from(error: GroupOutOfRange) -> Self {
        Self::Groups(error)
    }
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NothingToResume => f.write_str("there is no run to resume"),
            Self::Engine(error) => write!(f, "the annealing engine failed: {error}"),
            Self::Groups(error) => write!(f, "the groups do not fit the model: {error}"),
        }
    }
}

impl core::error::Error for SampleError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::NothingToResume => None,
            Self::Engine(error) => Some(error),
            Self::Groups(error) => Some(error),
        }
    }
}

impl From<temper_san::Error> for SampleError {
    fn from(error: temper_san::Error) -> Self {
        Self::Engine(error)
    }
}
