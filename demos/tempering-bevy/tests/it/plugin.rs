//! Tests of the plugin and its system.

use atlas_session::Run;
use bevy_app::App;
use bevy_ecs::entity::Entity;
use bevy_ecs::message::Messages;
use tempering::live::{Budget, Error, Session, run_frame};
use tempering_bevy::{
    PacerSettings, Paused, Solver, SolverBudget, SolverFailed, SolverFinished, SolverStatus,
    TemperPlugin,
};

use crate::failing::Failing;

/// Number of proposals of the atlas runs; small, so that the tests stay fast.
const STEPS: u64 = 20_000;

/// Returns an app with the plugin for atlas runs and for the failing session.
fn app() -> App {
    let mut app = App::new();
    app.add_plugins((
        TemperPlugin::<Run>::default(),
        TemperPlugin::<Failing>::default(),
    ));

    app
}

/// Returns the status of `entity`.
fn status(app: &App, entity: Entity) -> SolverStatus {
    *app.world()
        .get::<SolverStatus>(entity)
        .expect("solver entity")
}

/// Returns the number of messages of type `M` written in the last two updates.
fn messages<M: bevy_ecs::message::Message>(app: &App) -> usize {
    app.world().resource::<Messages<M>>().len()
}

/// A fixed budget walks the run frame by frame to the same end as one large call, and the
/// completion is announced once.
#[test]
fn a_fixed_budget_reproduces_the_run() {
    let mut reference = Run::new(5, STEPS).unwrap();
    run_frame(&mut reference, Budget::Steps(u32::MAX)).unwrap();

    let mut app = app();
    let solver = app
        .world_mut()
        .spawn((
            Solver(Run::new(5, STEPS).unwrap()),
            SolverBudget::Fixed(Budget::Steps(1000)),
        ))
        .id();

    for _ in 0..20 {
        app.update();
    }

    assert_eq!(messages::<SolverFinished>(&app), 1);

    for _ in 0..5 {
        app.update();
    }

    let done = status(&app, solver);
    let run = &app.world().get::<Solver<Run>>(solver).unwrap().0;

    assert_eq!(done.frames, 20, "a completed solver is skipped");
    assert_eq!(done.spent.steps, 20_000);
    assert_eq!(done.telemetry, reference.telemetry());
    assert_eq!(run.best(), reference.best());
}

/// The required components are inserted, and the default budget is paced.
#[test]
fn spawning_the_solver_alone_is_enough() {
    let mut app = app();
    let solver = app
        .world_mut()
        .spawn(Solver(Run::new(1, STEPS).unwrap()))
        .id();

    app.update();

    let budget = app.world().get::<SolverBudget>(solver).unwrap();

    assert!(matches!(budget, SolverBudget::Paced(_)));
    assert_eq!(status(&app, solver).frames, 1);
    assert!(status(&app, solver).telemetry.step > 0);
}

/// A paced solver spends what its pacer allows and records its timing.
#[test]
fn a_paced_budget_records_its_timing() {
    let settings = PacerSettings {
        initial_work_units: 64,
        ..PacerSettings::default()
    };
    let mut app = app();
    let solver = app
        .world_mut()
        .spawn((
            Solver(Run::new(2, STEPS).unwrap()),
            SolverBudget::paced(settings).unwrap(),
        ))
        .id();

    app.update();

    let first = status(&app, solver);
    let frame = first.last_frame.unwrap();

    assert!(frame.spent.work_units <= 64);
    assert!(first.last_seconds >= 0.0);
}

/// A paused solver keeps its state until the marker is removed.
#[test]
fn paused_solvers_wait() {
    let mut app = app();
    let solver = app
        .world_mut()
        .spawn((
            Solver(Run::new(3, STEPS).unwrap()),
            SolverBudget::Fixed(Budget::Steps(100)),
            Paused,
        ))
        .id();

    app.update();
    assert_eq!(status(&app, solver).frames, 0);

    app.world_mut().entity_mut(solver).remove::<Paused>();
    app.update();

    assert_eq!(status(&app, solver).frames, 1);
    assert_eq!(status(&app, solver).telemetry.step, 100);
}

/// An error is recorded and announced once, and the solver is not advanced again.
#[test]
fn a_failed_solver_stops() {
    let mut app = app();
    let solver = app
        .world_mut()
        .spawn((
            Solver(Failing::default()),
            SolverBudget::Fixed(Budget::Steps(10)),
        ))
        .id();

    for _ in 0..3 {
        app.update();
    }

    assert_eq!(messages::<SolverFailed>(&app), 1);

    for _ in 0..3 {
        app.update();
    }

    let failed = status(&app, solver);
    let session = &app.world().get::<Solver<Failing>>(solver).unwrap().0;

    assert_eq!(failed.error, Some(Error::NonFiniteEnergy));
    assert_eq!(failed.frames, 2, "the failing frame is not counted");
    assert_eq!(session.calls, 3);
    assert!(failed.is_done());
}

/// Several solvers of different types run side by side.
#[test]
fn solvers_are_independent() {
    let mut app = app();
    let world = app.world_mut();
    let first = world
        .spawn((
            Solver(Run::new(4, STEPS).unwrap()),
            SolverBudget::Fixed(Budget::Steps(10)),
        ))
        .id();
    let second = world
        .spawn((
            Solver(Run::new(4, STEPS).unwrap()),
            SolverBudget::Fixed(Budget::Steps(30)),
        ))
        .id();
    let failing = world.spawn(Solver(Failing::default())).id();

    app.update();

    assert_eq!(status(&app, first).telemetry.step, 10);
    assert_eq!(status(&app, second).telemetry.step, 30);
    assert_eq!(status(&app, failing).frames, 1);
}
