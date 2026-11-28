//! The HUD: run figures, frame figures and key help as one text block.

use core::fmt::Write as _;

use atlas_session::Run;
use bevy::prelude::*;
use tempering::live::Telemetry;
use tempering_bevy::{Paused, Solver, SolverBudget, SolverStatus};

use crate::Atlas;

/// Marks the HUD text entity.
#[derive(Component, Debug, Clone, Copy)]
pub struct Hud;

/// Font size of the HUD, in logical pixels.
const FONT_SIZE: f32 = 15.0;

/// Spawns the HUD text in the top left corner.
pub fn spawn(mut commands: Commands) {
    commands.spawn((
        Hud,
        Text::new(""),
        TextFont::from_font_size(FONT_SIZE),
        TextColor(Color::srgb(0.88, 0.90, 0.93)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(16.0),
            ..default()
        },
    ));
}

/// The run entity's components the HUD reads.
type Shown<'a> = (
    &'a Solver<Run>,
    &'a SolverStatus,
    &'a SolverBudget,
    Has<Paused>,
);

/// Rewrites the HUD from the run's status.
pub fn update(runs: Query<Shown, With<Atlas>>, mut huds: Query<&mut Text, With<Hud>>) {
    let Ok((solver, status, budget, paused)) = runs.single() else {
        return;
    };

    for mut text in &mut huds {
        text.0 = describe(&solver.0, status, budget, paused);
    }
}

/// Returns the HUD text.
fn describe(run: &Run, status: &SolverStatus, budget: &SolverBudget, paused: bool) -> String {
    let mut text = String::new();
    run_lines(&mut text, run, &status.telemetry, paused);
    frame_lines(&mut text, status, budget);
    text.push_str("current layout (left), best layout (right)   Space pause   R next seed   Up/Down solver time per frame");

    text
}

/// Appends the lines about the run as a whole.
fn run_lines(text: &mut String, run: &Run, telemetry: &Telemetry, paused: bool) {
    let summary = run.summary();
    let state = if telemetry.complete {
        "done"
    } else if paused {
        "paused"
    } else {
        "annealing"
    };

    let _ = writeln!(
        text,
        "seed {}   step {} of {} ({:.1} %)   {state}",
        run.seed(),
        telemetry.step,
        run.steps(),
        100.0 * run.progress()
    );
    let _ = writeln!(
        text,
        "energy {:.0}   best {:.0}   temperature {:.2}",
        telemetry.energy,
        telemetry.best_energy,
        telemetry.temperature.unwrap_or(0.0)
    );
    let _ = writeln!(
        text,
        "accepted {}   rejected {}   overlap {} sq px   overflow {} sq px   fill {:.1} %",
        telemetry.accepted,
        telemetry.rejected,
        summary.overlap,
        summary.overflow,
        100.0 * summary.fill
    );
}

/// Appends the line about the last frame.
fn frame_lines(text: &mut String, status: &SolverStatus, budget: &SolverBudget) {
    let Some(frame) = status.last_frame else {
        text.push('\n');
        return;
    };

    let target = match budget {
        SolverBudget::Paced(pacer) => pacer.settings().target_seconds * 1e3,
        SolverBudget::Fixed(_) => 0.0,
    };

    let _ = writeln!(
        text,
        "last frame: {} work units in {:.2} ms (target {target:.2} ms)   {} proposals, {:.0} % accepted",
        frame.spent.work_units,
        status.last_seconds * 1e3,
        frame.accepted + frame.rejected,
        100.0 * frame.acceptance_rate().unwrap_or(0.0)
    );
}
