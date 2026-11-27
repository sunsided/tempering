//! Engine-neutral frame driver for temper solvers.
//!
//! A game loop, a browser `requestAnimationFrame` callback and a Bevy system all want the
//! same thing from a solver: spend a bounded amount of work per frame, then show what
//! happened. This crate is that shared layer. It knows nothing about any engine, does not
//! allocate and builds for `no_std` targets, so the Bevy plugin `temper-bevy` and the
//! browser demos are thin wrappers around it.
//!
//! - [`Session`]: something that can be advanced by a [`Budget`] and reports
//!   [`Telemetry`]. [`AnnealSession`] bundles a `temper-san` [`Annealer`](temper_san::Annealer)
//!   with its problem, proposal and random number generator; a FEM solve or a hybrid
//!   optimizer implements the trait directly.
//! - [`Telemetry`]: the figures a HUD shows, as `f64` regardless of the energy type:
//!   energy, best energy, temperature, accepted and rejected proposals, inner solver
//!   iterations.
//! - [`Frame`]: what one frame did, the difference of two telemetry readings plus the
//!   [`Work`] spent. [`run_frame`] advances a session by one budget and returns it.
//! - [`Pacer`]: picks the work-unit budget of the next frame so that a frame takes about a
//!   target time, from the measured throughput of earlier frames. The caller measures time;
//!   the pacer never reads a clock, so it works the same in a browser, on a desktop and in
//!   a test.
//!
//! ```mermaid
//! flowchart LR
//!     P[Pacer::budget] --> F[run_frame]
//!     F --> S[Session::advance]
//!     S --> T[Telemetry before / after]
//!     T --> R[Frame]
//!     R --> H[HUD]
//!     R --> M[Pacer::record with measured time]
//!     M --> P
//! ```
//!
//! # Examples
//!
//! Drive a one-dimensional toy problem in frames of 256 proposals:
//!
//! ```
//! use rand_core::Rng;
//! use temper_live::{AnnealSession, Budget, Session, run_frame};
//! use temper_san::rng::SplitMix64;
//! use temper_san::{Annealer, Error, Evaluation, Geometric, Proposal, ReversibleProblem, Symmetric};
//!
//! /// A position on the integer line; the energy is its square.
//! struct Line(i64);
//!
//! impl ReversibleProblem for Line {
//!     type Move = i64;
//!     type Undo = i64;
//!     type Energy = f64;
//!
//!     fn energy(&self) -> f64 {
//!         (self.0 * self.0) as f64
//!     }
//!
//!     fn evaluate(&self, mv: &i64) -> Evaluation<f64> {
//!         let next = self.0 + mv;
//!         Evaluation::new((next * next - self.0 * self.0) as f64)
//!     }
//!
//!     fn apply(&mut self, mv: &i64, _delta: f64) -> i64 {
//!         self.0 += mv;
//!         *mv
//!     }
//!
//!     fn undo(&mut self, mv: i64) {
//!         self.0 -= mv;
//!     }
//! }
//!
//! /// One unit to the left or to the right.
//! struct Step;
//!
//! impl Proposal<Line> for Step {
//!     fn propose<R: Rng + ?Sized>(&mut self, _: &Line, rng: &mut R) -> i64 {
//!         if rng.next_u32() & 1 == 0 { -1 } else { 1 }
//!     }
//! }
//!
//! let problem = Line(40);
//! let schedule = Geometric::between(50.0, 0.01, 4096)?;
//! let annealer = Annealer::new(schedule, &problem)?.with_step_limit(4096);
//! let mut session = AnnealSession::new(annealer, problem, Symmetric(Step), SplitMix64::new(7));
//!
//! while !session.telemetry().complete {
//!     let frame = run_frame(&mut session, Budget::Steps(256))?;
//!     assert!(frame.accepted + frame.rejected <= 256);
//! }
//!
//! assert!(session.telemetry().best_energy < 1600.0);
//! # Ok::<(), Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod anneal;
mod frame;
mod pacer;
mod reading;
mod session;

pub use anneal::AnnealSession;
pub use frame::{Frame, run_frame};
pub use pacer::{Pacer, PacerSettings};
pub use reading::Reading;
pub use session::{Session, Telemetry};
pub use temper_core::{Budget, Error, Progress, StopReason, Work};
