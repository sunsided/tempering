//! Bevy demo: the texture atlas of the `rectangle_packing` example, annealed live.
//!
//! The left panel shows the current layout, the right panel the best layout found so far.
//! Rectangles that overlap another one are drawn red, rectangles that stick out of the atlas
//! orange, all others green. The HUD shows the figures of [`tempering::live::Telemetry`] and of
//! the last frame.
//!
//! ```text
//! cargo run --release --manifest-path demos/Cargo.toml -p bevy-atlas -- [SEED] [STEPS]
//! ```
//!
//! Keys: Space pauses and resumes, R restarts with the next seed, Up and Down double or
//! halve the solver's time per frame.
//!
//! The annealer runs inside the frame, in the system of `tempering-bevy`, with a budget that a
//! pacer adapts to the target time. Pausing, restarting and changing the target never change
//! the path of a run, only how many frames it takes.

#![forbid(unsafe_code)]

mod draw;
mod hud;
mod input;

use atlas_session::Run;
use bevy::prelude::*;
use tempering_bevy::{PacerSettings, Solver, SolverBudget, TemperPlugin, TemperSystems};

/// Seed used when none is given on the command line.
const DEFAULT_SEED: u64 = 2026;

/// Number of proposals of a run when none is given on the command line.
const DEFAULT_STEPS: u64 = 2_000_000;

/// Solver time per frame at start, in seconds.
const DEFAULT_TARGET_SECONDS: f64 = 0.004;

/// What the next run is created from; changed by restarting.
#[derive(Resource, Debug, Clone, Copy)]
struct Demo {
    /// Seed of the current run's instance.
    seed: u64,
    /// Number of proposals per run.
    steps: u64,
}

/// Marks the entity of the annealing run.
#[derive(Component, Debug, Clone, Copy)]
struct Atlas;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let demo = Demo {
        seed: parse_or(arguments.next(), DEFAULT_SEED),
        steps: parse_or(arguments.next(), DEFAULT_STEPS).max(1),
    };

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "tempering: texture atlas".into(),
                resolution: (1400, 820).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(TemperPlugin::<Run>::default())
        .insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.10)))
        .insert_resource(demo)
        .add_systems(Startup, (spawn_camera, spawn_run, hud::spawn))
        .add_systems(Update, input::handle.before(TemperSystems::Advance))
        .add_systems(
            Update,
            (draw::layouts, hud::update).after(TemperSystems::Advance),
        )
        .run();
}

/// Parses an optional command line argument, falling back to `default` if absent or invalid.
fn parse_or(argument: Option<String>, default: u64) -> u64 {
    argument
        .and_then(|text| text.parse().ok())
        .unwrap_or(default)
}

/// Spawns the 2D camera.
fn spawn_camera(mut commands: Commands) {
    commands.spawn(Camera2d);
}

/// Spawns the annealing run described by [`Demo`].
#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy hands system parameters over by value"
)]
fn spawn_run(mut commands: Commands, demo: Res<Demo>) {
    commands.spawn(run_bundle(*demo));
}

/// Returns the components of a fresh run for `demo`.
fn run_bundle(demo: Demo) -> (Atlas, Solver<Run>, SolverBudget) {
    let run = Run::new(demo.seed, demo.steps).expect("the step count is at least one");
    let budget = SolverBudget::paced(PacerSettings {
        target_seconds: DEFAULT_TARGET_SECONDS,
        ..PacerSettings::default()
    })
    .expect("the demo's pacer settings are valid");

    (Atlas, Solver(run), budget)
}
