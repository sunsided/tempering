//! Bevy plugin that advances tempering and femto solvers by a work budget per frame.
//!
//! A tempering or femto solver never runs to completion in one call: it is advanced by a budget and
//! resumes exactly where it stopped. That fits a game loop, where each frame can afford a
//! few milliseconds of optimization. This crate is the Bevy side of that, and the only
//! place in the repository that depends on Bevy. Everything engine-neutral (sessions,
//! telemetry, pacing) lives in `tempering::live`; this crate maps it onto entities.
//!
//! - [`Solver<S>`]: a component holding a [`Session`]: an annealing run
//!   ([`AnnealSession`](tempering::live::AnnealSession)), a FEM solve, or anything else that
//!   implements the trait.
//! - [`SolverBudget`]: how much the solver may spend per frame, either a fixed
//!   [`Budget`](tempering::live::Budget) or a [`Pacer`] that follows a target frame time.
//! - [`SolverStatus`]: the HUD figures, updated every frame: [`Telemetry`], the last
//!   [`Frame`](tempering::live::Frame), the time it took and the work spent in total.
//! - [`Paused`]: a marker that skips the solver until it is removed.
//! - [`SolverFinished`] and [`SolverFailed`]: messages written once when a run completes or
//!   reports an error.
//! - [`TemperPlugin<S>`]: adds the system that advances every `Solver<S>` once per frame,
//!   in [`TemperSystems::Advance`] of the [`Update`](bevy_app::Update) schedule.
//!
//! `SolverBudget` and `SolverStatus` are required components of `Solver<S>`, so spawning
//! the solver alone is enough; insert a `SolverBudget` to choose the budget.
//!
//! ```mermaid
//! flowchart LR
//!     B[SolverBudget] --> A[advance_solvers]
//!     S[Solver&lt;S&gt;] --> A
//!     A -->|run_frame| S
//!     A --> T[SolverStatus]
//!     A -->|on completion| F[SolverFinished]
//!     A -->|on error| E[SolverFailed]
//!     T --> H[HUD systems]
//! ```
//!
//! # Examples
//!
//! ```
//! use bevy_app::App;
//! use tempering_bevy::{Solver, SolverBudget, SolverStatus, TemperPlugin};
//! use tempering::live::{Budget, Error, Progress, Session, StopReason, Telemetry, Work};
//!
//! /// A countdown that finishes after ten steps.
//! struct Countdown(u64);
//!
//! impl Session for Countdown {
//!     fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
//!         let steps = budget.remaining().min(self.0);
//!         self.0 -= steps;
//!         *budget = Budget::Steps(0);
//!
//!         let stop = if self.0 == 0 { StopReason::Completed } else { StopReason::BudgetExhausted };
//!         Ok(Progress::new(Work::new(steps as u32, 0, steps), stop))
//!     }
//!
//!     fn telemetry(&self) -> Telemetry {
//!         Telemetry { step: 10 - self.0, complete: self.0 == 0, ..Telemetry::default() }
//!     }
//! }
//!
//! let mut app = App::new();
//! app.add_plugins(TemperPlugin::<Countdown>::default());
//!
//! let solver = app
//!     .world_mut()
//!     .spawn((Solver(Countdown(10)), SolverBudget::Fixed(Budget::Steps(4))))
//!     .id();
//!
//! for _ in 0..3 {
//!     app.update();
//! }
//!
//! let status = app.world().get::<SolverStatus>(solver).unwrap();
//! assert!(status.telemetry.complete);
//! assert_eq!(status.frames, 3);
//! ```

#![forbid(unsafe_code)]

mod budget;
mod messages;
mod plugin;
mod solver;
mod status;
mod system;

pub use budget::SolverBudget;
pub use messages::{SolverFailed, SolverFinished};
pub use plugin::{TemperPlugin, TemperSystems};
pub use solver::{Paused, Solver};
pub use status::SolverStatus;
pub use system::advance_solvers;
pub use tempering::live::{Pacer, PacerSettings, Session, Telemetry};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
