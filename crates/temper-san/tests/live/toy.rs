//! A small annealing problem shared by the tests.

use rand_core::Rng;
use temper_san::live::AnnealSession;
use temper_san::rng::SplitMix64;
use temper_san::{
    Annealer, EnergyOnly, Evaluation, Geometric, Metropolis, Proposal, ReversibleProblem, Symmetric,
};

/// A position on the integer line; the energy is its square.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Line(pub i64);

impl ReversibleProblem for Line {
    type Move = i64;
    type Undo = i64;
    type Energy = f64;

    fn energy(&self) -> f64 {
        square(self.0)
    }

    fn evaluate(&self, mv: &i64) -> Evaluation<f64> {
        Evaluation::with_work(square(self.0 + mv) - square(self.0), 3)
    }

    fn apply(&mut self, mv: &i64, _delta: f64) -> i64 {
        self.0 += mv;
        *mv
    }

    fn undo(&mut self, mv: i64) {
        self.0 -= mv;
    }
}

/// Returns `value²` as an exact `f64` for the small values of the tests.
fn square(value: i64) -> f64 {
    let value = i32::try_from(value).expect("toy positions stay small");

    f64::from(value) * f64::from(value)
}

/// One unit to the left or to the right, with equal probability.
#[derive(Debug, Clone, Copy)]
pub struct Step;

impl Proposal<Line> for Step {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Line, rng: &mut R) -> i64 {
        if rng.next_u32() & 1 == 0 { -1 } else { 1 }
    }
}

/// The session type of the toy problem.
pub type ToySession =
    AnnealSession<Line, Geometric<f64>, EnergyOnly, Metropolis, Symmetric<Step>, SplitMix64>;

/// Number of proposals of a toy run.
pub const STEPS: u64 = 4_000;

/// Returns a toy run that starts at 30 and cools from 40 to 0.05 over [`STEPS`] proposals.
pub fn session(seed: u64) -> ToySession {
    let problem = Line(30);
    let schedule = Geometric::between(40.0, 0.05, STEPS).expect("valid schedule");
    let annealer = Annealer::new(schedule, &problem)
        .expect("finite energy")
        .with_step_limit(STEPS);

    AnnealSession::new(annealer, problem, Symmetric(Step), SplitMix64::new(seed))
}
