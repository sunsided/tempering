//! Keyboard controls: pause, current or best, restart, solver time per frame.

use bevy::prelude::*;
use bridge_session::Run;
use tempering_bevy::{Paused, Solver, SolverBudget, SolverStatus};

use crate::{Bridge, Demo, run_bundle};

/// Shortest solver time per frame the Down key goes to, in seconds.
const MIN_TARGET_SECONDS: f64 = 0.000_25;

/// Longest solver time per frame the Up key goes to, in seconds.
const MAX_TARGET_SECONDS: f64 = 0.064;

/// The run entity's components the controls change.
type Controlled<'a> = (Entity, Has<Paused>, &'a mut SolverBudget);

/// Applies the keys pressed this frame.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy hands system parameters over by value"
)]
pub fn handle(
    keys: Res<ButtonInput<KeyCode>>,
    mut commands: Commands,
    mut demo: ResMut<Demo>,
    mut runs: Query<Controlled, With<Bridge>>,
) {
    if keys.just_pressed(KeyCode::KeyB) {
        demo.show_best = !demo.show_best;
    }

    for (entity, paused, mut budget) in &mut runs {
        if keys.just_pressed(KeyCode::Space) {
            toggle_pause(&mut commands, entity, paused);
        }

        if keys.just_pressed(KeyCode::ArrowUp) {
            scale_target(&mut budget, 2.0);
        }

        if keys.just_pressed(KeyCode::ArrowDown) {
            scale_target(&mut budget, 0.5);
        }

        if keys.just_pressed(KeyCode::KeyR) {
            demo.seed = demo.seed.wrapping_add(1);
            restart(&mut commands, entity, *demo);
        }
    }
}

/// Pauses a running solver or resumes a paused one.
fn toggle_pause(commands: &mut Commands, entity: Entity, paused: bool) {
    if paused {
        commands.entity(entity).remove::<Paused>();
    } else {
        commands.entity(entity).insert(Paused);
    }
}

/// Multiplies the pacer's target time by `factor`, within the allowed range.
fn scale_target(budget: &mut SolverBudget, factor: f64) {
    if let SolverBudget::Paced(pacer) = budget {
        let target = (pacer.settings().target_seconds * factor)
            .clamp(MIN_TARGET_SECONDS, MAX_TARGET_SECONDS);

        pacer
            .set_target_seconds(target)
            .expect("the target stays within a positive range");
    }
}

/// Replaces the run of `entity` by a fresh one for `demo`, with a fresh status.
fn restart(commands: &mut Commands, entity: Entity, demo: Demo) {
    commands
        .entity(entity)
        .remove::<(Solver<Run>, SolverStatus, Paused)>()
        .insert((run_bundle(demo), SolverStatus::default()));
}
