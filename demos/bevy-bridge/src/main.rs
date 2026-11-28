//! Bevy demo: the truss bridge of the `truss_bridge` example, annealed live.
//!
//! Simulated annealing changes which members exist, their sections and the joint
//! positions; every candidate is scored by a static `femto` solve. The top panel shows the
//! structure (steel dark, aluminium light, more parallel strokes for a larger section), the
//! bottom panel the FEM result: tension blue, compression red, faint for idle members,
//! with the deformed shape exaggerated forty times in gray. The HUD on the right shows the
//! figures of the research report: energy, best energy, temperature, accepted and rejected
//! proposals, FEM iterations and work units per frame.
//!
//! ```text
//! cargo run --release --manifest-path demos/Cargo.toml -p bevy-bridge -- [SEED] [STEPS]
//! ```
//!
//! Keys: Space pauses and resumes, B switches between the current and the best design,
//! R restarts with the next seed, Up and Down double or halve the solver's time per frame.

#![forbid(unsafe_code)]

mod draw;
mod hud;
mod input;

use bevy::prelude::*;
use bridge_session::{Run, Settings};
use tempering_bevy::{PacerSettings, Solver, SolverBudget, TemperPlugin, TemperSystems};

/// Seed used when none is given on the command line; the one the example documents.
const DEFAULT_SEED: u64 = 2026;

/// Number of proposals of a run when none is given on the command line.
const DEFAULT_STEPS: u64 = 40_000;

/// Solver time per frame at start, in seconds.
const DEFAULT_TARGET_SECONDS: f64 = 0.004;

/// What the next run is created from and what is shown; changed by the keys.
#[derive(Resource, Debug, Clone, Copy)]
struct Demo {
    /// Seed of the current run.
    seed: u64,
    /// Number of proposals per run.
    steps: u64,
    /// Whether the panels show the best design instead of the current one.
    show_best: bool,
}

/// Marks the entity of the annealing run.
#[derive(Component, Debug, Clone, Copy)]
struct Bridge;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let demo = Demo {
        seed: parse_or(arguments.next(), DEFAULT_SEED),
        steps: parse_or(arguments.next(), DEFAULT_STEPS).max(1),
        show_best: false,
    };

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "tempering: truss bridge".into(),
                resolution: (1400, 900).into(),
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
            (draw::panels, hud::update).after(TemperSystems::Advance),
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
fn run_bundle(demo: Demo) -> (Bridge, Solver<Run>, SolverBudget) {
    let settings = Settings {
        seed: demo.seed,
        steps: demo.steps,
        ..Settings::default()
    };
    let run = Run::new(settings).expect("the ground structure always solves");
    let budget = SolverBudget::paced(PacerSettings {
        target_seconds: DEFAULT_TARGET_SECONDS,
        initial_work_units: 2_000,
        ..PacerSettings::default()
    })
    .expect("the demo's pacer settings are valid");

    (Bridge, Solver(run), budget)
}
