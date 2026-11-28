//! Small test problems with known optima.

use temper_san::moves::{
    Closure, Nudge, Point, Sequence, SequenceMove, Shift, TourMove, path_delta,
};
use temper_san::{Evaluation, ReversibleProblem, Snapshot};

/// Number of cities of [`Ring`].
pub const CITIES: usize = 12;

/// Cities evenly spaced on a circle, visited in a scrambled order.
#[derive(Debug, Clone)]
pub struct Ring {
    /// The visiting order: city indices.
    pub order: [u8; CITIES],
}

impl Ring {
    /// Creates the tour in a fixed scrambled order.
    pub fn scrambled() -> Self {
        let mut order = [0; CITIES];

        for (slot, city) in order.iter_mut().zip((0..CITIES).map(|i| (i * 5) % CITIES)) {
            *slot = u8::try_from(city).unwrap();
        }

        Self { order }
    }

    /// Returns the length of the optimal tour: the perimeter of the regular polygon.
    pub fn optimum() -> f64 {
        let n = f64::from(u8::try_from(CITIES).unwrap());

        n * 2.0 * (core::f64::consts::PI / n).sin()
    }
}

/// Returns the distance between two cities on the unit circle.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "`path_delta` hands items by reference"
)]
pub fn chord(a: &u8, b: &u8) -> f64 {
    let count = f64::from(u8::try_from(CITIES).unwrap());
    let angle = |city: &u8| f64::from(*city) * 2.0 * core::f64::consts::PI / count;
    let (ax, ay) = (angle(a).cos(), angle(a).sin());
    let (bx, by) = (angle(b).cos(), angle(b).sin());

    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

impl Sequence for Ring {
    fn sequence_len(&self) -> usize {
        CITIES
    }
}

impl ReversibleProblem for Ring {
    type Move = TourMove;
    type Undo = TourMove;
    type Energy = f64;

    fn energy(&self) -> f64 {
        (0..CITIES)
            .map(|i| chord(&self.order[i], &self.order[(i + 1) % CITIES]))
            .sum()
    }

    fn evaluate(&self, mv: &TourMove) -> Evaluation<f64> {
        Evaluation::with_work(path_delta(mv, &self.order, Closure::Closed, chord), 8)
    }

    fn apply(&mut self, mv: &TourMove, _delta: f64) -> TourMove {
        mv.apply(&mut self.order);
        mv.inverse()
    }

    fn undo(&mut self, undo: TourMove) {
        undo.apply(&mut self.order);
    }
}

impl Snapshot for Ring {
    type Snapshot = [u8; CITIES];

    fn snapshot_into(&self, out: &mut [u8; CITIES]) {
        *out = self.order;
    }

    fn restore_from(&mut self, snapshot: &[u8; CITIES]) {
        self.order = *snapshot;
    }
}

/// The Rastrigin function in two dimensions: global minimum zero at the origin, a local
/// minimum near every integer point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rastrigin(pub [f64; 2]);

/// A move of [`Rastrigin`]: one coordinate or both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointMove {
    /// One coordinate.
    Nudge(Nudge<f64>),
    /// Both coordinates.
    Shift(Shift<f64, 2>),
}

impl From<Nudge<f64>> for PointMove {
    fn from(mv: Nudge<f64>) -> Self {
        Self::Nudge(mv)
    }
}

impl From<Shift<f64, 2>> for PointMove {
    fn from(mv: Shift<f64, 2>) -> Self {
        Self::Shift(mv)
    }
}

impl Rastrigin {
    /// Returns the energy at `x`.
    fn at(x: &[f64; 2]) -> f64 {
        x.iter()
            .map(|x| x * x - 10.0 * (2.0 * core::f64::consts::PI * x).cos() + 10.0)
            .sum()
    }

    /// Returns the point after `mv`.
    fn moved(&self, mv: &PointMove) -> [f64; 2] {
        let mut x = self.0;

        match mv {
            PointMove::Nudge(nudge) => nudge.apply(&mut x),
            PointMove::Shift(shift) => shift.apply(&mut x),
        }

        x
    }
}

impl Point<f64> for Rastrigin {
    fn dimension(&self) -> usize {
        2
    }

    fn coordinate(&self, index: usize) -> f64 {
        self.0[index]
    }
}

impl ReversibleProblem for Rastrigin {
    type Move = PointMove;
    type Undo = [f64; 2];
    type Energy = f64;

    fn energy(&self) -> f64 {
        Self::at(&self.0)
    }

    fn evaluate(&self, mv: &PointMove) -> Evaluation<f64> {
        (Self::at(&self.moved(mv)) - Self::at(&self.0)).into()
    }

    fn apply(&mut self, mv: &PointMove, _delta: f64) -> [f64; 2] {
        let old = self.0;
        self.0 = self.moved(mv);

        old
    }

    fn undo(&mut self, undo: [f64; 2]) {
        self.0 = undo;
    }
}

impl Snapshot for Rastrigin {
    type Snapshot = [f64; 2];

    fn snapshot_into(&self, out: &mut [f64; 2]) {
        *out = self.0;
    }

    fn restore_from(&mut self, snapshot: &[f64; 2]) {
        self.0 = *snapshot;
    }
}

/// Number of spins of [`Chain`].
pub const SPINS: usize = 10;

/// A ferromagnetic Ising ring: energy `−Σ sᵢ sᵢ₊₁`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chain(pub [i8; SPINS]);

impl Chain {
    /// Returns the exact `ln Z(β)` by enumerating all states.
    pub fn ln_partition(beta: f64) -> f64 {
        let states = 1_u32 << SPINS;
        let z: f64 = (0..states)
            .map(|bits| {
                let spins = core::array::from_fn(|i| if (bits >> i) & 1 == 1 { 1 } else { -1 });
                (-beta * f64::from(Chain(spins).total())).exp()
            })
            .sum();

        z.ln()
    }

    /// Returns the energy as an integer.
    fn total(&self) -> i32 {
        -(0..SPINS)
            .map(|i| i32::from(self.0[i]) * i32::from(self.0[(i + 1) % SPINS]))
            .sum::<i32>()
    }
}

impl ReversibleProblem for Chain {
    type Move = usize;
    type Undo = usize;
    type Energy = f64;

    fn energy(&self) -> f64 {
        f64::from(self.total())
    }

    fn evaluate(&self, &i: &usize) -> Evaluation<f64> {
        let neighbours =
            i32::from(self.0[(i + SPINS - 1) % SPINS]) + i32::from(self.0[(i + 1) % SPINS]);

        f64::from(2 * i32::from(self.0[i]) * neighbours).into()
    }

    fn apply(&mut self, &i: &usize, _delta: f64) -> usize {
        self.0[i] = -self.0[i];
        i
    }

    fn undo(&mut self, i: usize) {
        self.0[i] = -self.0[i];
    }
}

impl Snapshot for Chain {
    type Snapshot = [i8; SPINS];

    fn snapshot_into(&self, out: &mut [i8; SPINS]) {
        *out = self.0;
    }

    fn restore_from(&mut self, snapshot: &[i8; SPINS]) {
        self.0 = *snapshot;
    }
}

/// Proposes to flip a uniformly chosen spin of a [`Chain`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Flip;

impl temper_san::Proposal<Chain> for Flip {
    fn propose<R: rand_core::Rng + ?Sized>(&mut self, _: &Chain, rng: &mut R) -> usize {
        temper_san::moves::index::below(rng, SPINS)
    }
}
