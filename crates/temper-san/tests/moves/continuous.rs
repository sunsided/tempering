//! Continuous generators: steps stay in their bounds, follow the temperature, and undo
//! bit for bit.

use temper_san::moves::{Kernel, Nudge, Nudges, Point, Shift, Shifts, Step};
use temper_san::rng::SplitMix64;
use temper_san::{Evaluation, Proposal, ReversibleProblem};

/// A point in the plane with a quadratic bowl as its energy.
#[derive(Debug, Clone, PartialEq)]
struct Plane([f64; 2]);

/// Either kind of continuous move on the plane.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PlaneMove {
    /// One coordinate.
    Nudge(Nudge<f64>),
    /// Both coordinates.
    Shift(Shift<f64, 2>),
}

impl From<Nudge<f64>> for PlaneMove {
    fn from(mv: Nudge<f64>) -> Self {
        Self::Nudge(mv)
    }
}

impl From<Shift<f64, 2>> for PlaneMove {
    fn from(mv: Shift<f64, 2>) -> Self {
        Self::Shift(mv)
    }
}

impl Point<f64> for Plane {
    fn dimension(&self) -> usize {
        2
    }

    fn coordinate(&self, index: usize) -> f64 {
        self.0[index]
    }
}

impl ReversibleProblem for Plane {
    type Move = PlaneMove;
    type Undo = PlaneMove;
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.0.iter().map(|x| x * x).sum()
    }

    fn evaluate(&self, mv: &PlaneMove) -> Evaluation<f64> {
        let mut moved = self.clone();
        moved.apply(mv, 0.0);

        (moved.energy() - self.energy()).into()
    }

    fn apply(&mut self, mv: &PlaneMove, _delta: f64) -> PlaneMove {
        match mv {
            PlaneMove::Nudge(nudge) => {
                nudge.apply(&mut self.0);
                PlaneMove::Nudge(nudge.inverse())
            }
            PlaneMove::Shift(shift) => {
                shift.apply(&mut self.0);
                PlaneMove::Shift(shift.inverse())
            }
        }
    }

    fn undo(&mut self, undo: PlaneMove) {
        self.apply(&undo, 0.0);
    }
}

/// Reflected steps never leave the box, even with heavy-tailed Cauchy kernels.
#[test]
fn bounded_steps_stay_inside() {
    let step = Step::new(Kernel::Cauchy, 3.0).unwrap();
    let mut nudges = Nudges::new(step).within(-1.0, 1.0).unwrap();
    let mut shifts = Shifts::<f64, 2>::new(step).within(-1.0, 1.0).unwrap();
    let mut plane = Plane([0.9, -0.9]);
    let mut rng = SplitMix64::new(11);

    for _ in 0..2_000 {
        let nudge = nudges.propose(&plane, &mut rng);
        plane.apply(&nudge, 0.0);
        let shift = shifts.propose(&plane, &mut rng);
        plane.apply(&shift, 0.0);

        assert!(
            plane.0.iter().all(|x| (-1.0..=1.0).contains(x)),
            "{plane:?}"
        );
    }
}

/// Undoing a floating-point move restores the coordinates bit for bit.
#[test]
fn undo_is_bit_exact() {
    let step = Step::new(Kernel::Gaussian, 0.1).unwrap();
    let mut nudges = Nudges::new(step);
    let mut plane = Plane([0.1, 0.2]);
    let mut rng = SplitMix64::new(12);
    let original = plane.clone();

    for _ in 0..100 {
        let mv = nudges.propose(&plane, &mut rng);
        let undo = plane.apply(&mv, 0.0);
        plane.undo(undo);

        assert_eq!(plane, original);
    }
}

/// A cooled step proposes the current point again at temperature zero.
#[test]
fn frozen_steps_stay_put() {
    let step = Step::new(Kernel::Uniform, 1.0)
        .unwrap()
        .cooled(1.0, 0.5)
        .unwrap();
    let mut nudges = Nudges::new(step);
    let plane = Plane([0.5, 0.5]);
    let mut rng = SplitMix64::new(13);

    let PlaneMove::Nudge(mv) = nudges.propose_at(&plane, 0.0, &mut rng) else {
        panic!("nudges propose nudges");
    };

    assert_eq!(mv.from, mv.to);
}
