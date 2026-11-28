//! [`TemperPlugin`] and its system set.

use core::marker::PhantomData;

use bevy_app::{App, Plugin, Update};
use bevy_ecs::schedule::{IntoScheduleConfigs, SystemSet};
use temper_san::live::Session;

use crate::{SolverFailed, SolverFinished, advance_solvers};

/// Advances every [`Solver<S>`](crate::Solver) once per frame.
///
/// Add one plugin per session type. The system runs in [`TemperSystems::Advance`] of the
/// [`Update`] schedule; order systems that draw a solver after that set to see the state of
/// the current frame.
pub struct TemperPlugin<S> {
    /// The session type this plugin drives.
    session: PhantomData<fn() -> S>,
}

impl<S> Default for TemperPlugin<S> {
    fn default() -> Self {
        Self {
            session: PhantomData,
        }
    }
}

impl<S: Session + Send + Sync + 'static> Plugin for TemperPlugin<S> {
    fn build(&self, app: &mut App) {
        app.add_message::<SolverFinished>()
            .add_message::<SolverFailed>()
            .add_systems(Update, advance_solvers::<S>.in_set(TemperSystems::Advance));
    }
}

/// System sets of [`TemperPlugin`].
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TemperSystems {
    /// Advancing the solvers by their frame budget.
    Advance,
}
