//! The HUD: run figures, FEM figures, the last frame and key help as one text block.

use core::fmt::Write as _;

use bevy::prelude::*;
use bridge_session::Run;
use tempering_bevy::{Paused, Solver, SolverBudget, SolverStatus};

use crate::{Bridge, Demo};

/// Marks the HUD text entity.
#[derive(Component, Debug, Clone, Copy)]
pub struct Hud;

/// Font size of the HUD, in logical pixels.
const FONT_SIZE: f32 = 15.0;

/// Spawns the HUD text on the right.
pub fn spawn(mut commands: Commands) {
    commands.spawn((
        Hud,
        Text::new(""),
        TextFont::from_font_size(FONT_SIZE),
        TextColor(Color::srgb(0.88, 0.90, 0.93)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(16.0),
            right: Val::Px(20.0),
            width: Val::Px(400.0),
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
#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy hands system parameters over by value"
)]
pub fn update(
    runs: Query<Shown, With<Bridge>>,
    demo: Res<Demo>,
    mut huds: Query<&mut Text, With<Hud>>,
) {
    let Ok((solver, status, budget, paused)) = runs.single() else {
        return;
    };

    for mut text in &mut huds {
        text.0 = describe(&solver.0, status, budget, paused, demo.show_best);
    }
}

/// Returns the HUD text.
fn describe(
    run: &Run,
    status: &SolverStatus,
    budget: &SolverBudget,
    paused: bool,
    show_best: bool,
) -> String {
    let mut text = String::new();
    run_lines(&mut text, run, status, paused, show_best);
    design_lines(&mut text, run);
    frame_lines(&mut text, run, status, budget);
    text.push_str(
        "\nTop: structure, steel light, aluminium dark, strokes by section.\n\
         Bottom: tension blue, compression red, gray deformed x40.\n\n\
         Space pause   B current/best   R next seed   Up/Down solver time",
    );

    text
}

/// Appends the lines about the run as a whole.
fn run_lines(text: &mut String, run: &Run, status: &SolverStatus, paused: bool, best: bool) {
    let telemetry = &status.telemetry;
    let state = if telemetry.complete {
        "done"
    } else if paused {
        "paused"
    } else {
        "annealing"
    };
    let shown = if best {
        "best design"
    } else {
        "current design"
    };

    let _ = writeln!(
        text,
        "seed {}   {state}, showing the {shown}",
        run.settings().seed
    );
    let _ = writeln!(
        text,
        "step {} of {} ({:.1} %)",
        telemetry.step,
        run.settings().steps,
        100.0 * run.progress()
    );
    let _ = writeln!(
        text,
        "energy {:.2} kg   best {:.2} kg",
        telemetry.energy, telemetry.best_energy
    );
    let _ = writeln!(
        text,
        "temperature {:.2} kg",
        telemetry.temperature.unwrap_or(0.0)
    );
    let _ = writeln!(
        text,
        "accepted {}   rejected {}",
        telemetry.accepted, telemetry.rejected
    );
}

/// Appends the objective terms of the current design and the FEM totals.
fn design_lines(text: &mut String, run: &Run) {
    let figures = run.figures();
    let terms = figures.terms;

    let _ = writeln!(
        text,
        "\ncurrent design: {} members, {:.0} kg",
        figures.members, terms.mass
    );
    let _ = writeln!(
        text,
        "compliance {:.0} J   overstress {:.3}   defects {}",
        terms.compliance, terms.overstress, terms.defects
    );
    let _ = writeln!(
        text,
        "peak deflection {:.2} mm",
        1e3 * figures.peak_displacement
    );
    let _ = writeln!(
        text,
        "FEM: {} solves, {} CG iterations in total",
        figures.fem_solves, figures.fem_iterations
    );
}

/// Appends the lines about the last frame.
fn frame_lines(text: &mut String, run: &Run, status: &SolverStatus, budget: &SolverBudget) {
    let (Some(frame), Some(inner)) = (status.last_frame, run.last_frame()) else {
        return;
    };

    let target = match budget {
        SolverBudget::Paced(pacer) => pacer.settings().target_seconds * 1e3,
        SolverBudget::Fixed(_) => 0.0,
    };

    let _ = writeln!(
        text,
        "\nlast frame: {} work units in {:.2} ms (target {target:.2} ms)",
        frame.spent.work_units,
        status.last_seconds * 1e3
    );
    let _ = writeln!(
        text,
        "{} proposals, {} FEM solves, {} CG iterations",
        frame.accepted + frame.rejected,
        inner.fem_solves,
        frame.solver_iterations
    );
}
