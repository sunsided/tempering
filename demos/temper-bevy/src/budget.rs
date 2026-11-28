//! The [`SolverBudget`] component.

use bevy_ecs::component::Component;
use temper_san::live::{Budget, Pacer, PacerSettings};

/// How much a [`Solver`](crate::Solver) may spend per frame.
#[derive(Component, Debug, Clone, Copy, PartialEq)]
pub enum SolverBudget {
    /// The same budget every frame, for example a fixed number of proposals. Reproducible
    /// frame by frame, but the time a frame takes depends on the machine.
    Fixed(Budget),
    /// A work-unit budget that follows a target time per frame, measured on this machine.
    /// The run's path stays the same; only the number of frames it takes changes.
    Paced(Pacer),
}

impl SolverBudget {
    /// Returns a paced budget with the given settings.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`](temper_san::live::Error::InvalidParameter) for
    /// settings [`Pacer::new`] refuses.
    pub fn paced(settings: PacerSettings) -> Result<Self, temper_san::live::Error> {
        Pacer::new(settings).map(Self::Paced)
    }

    /// Returns the budget of the next frame.
    #[must_use]
    pub const fn next(&self) -> Budget {
        match self {
            Self::Fixed(budget) => *budget,
            Self::Paced(pacer) => pacer.budget(),
        }
    }
}

impl Default for SolverBudget {
    /// A pacer with the default settings: four milliseconds per frame.
    fn default() -> Self {
        Self::Paced(Pacer::new(PacerSettings::default()).expect("the default settings are valid"))
    }
}
