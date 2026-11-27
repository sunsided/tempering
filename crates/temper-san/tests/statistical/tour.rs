//! The reference problem: a round trip through 20 cities on a grid.

use rand_core::Rng;
use temper_san::{Evaluation, Proposal, ReversibleProblem, Snapshot};

/// Number of cities.
pub const CITIES: usize = 20;

/// Number of grid columns; the cities fill a grid of five columns and four rows.
const COLUMNS: usize = 5;

/// Length of the shortest round trip.
///
/// Neighboring cities are one unit apart and a grid with an even number of cells has a
/// round trip that only uses such steps, so the optimum is one unit per city.
pub const OPTIMUM: f64 = 20.0;

/// A round trip through all cities of the grid, as the order in which they are visited.
#[derive(Debug, Clone, PartialEq)]
pub struct Tour {
    /// The cities in visiting order. Always a permutation of `0..CITIES`.
    order: [u8; CITIES],
}

/// Reverses the stretch of the tour between two positions: the 2-opt move.
///
/// Positions `first..=last` of the visiting order are reversed, with `first < last`. That
/// replaces the two tour edges entering and leaving the stretch by two others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reversal {
    /// First position of the stretch.
    first: usize,
    /// Last position of the stretch; greater than `first`.
    last: usize,
}

impl Tour {
    /// Creates a deliberately bad start tour, shuffled by `seed`.
    ///
    /// The cities are shuffled with a Fisher-Yates pass driven by `rng`, so every seed
    /// starts from a different tour of roughly random length (about 50 units).
    pub fn shuffled<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let mut order: [u8; CITIES] =
            core::array::from_fn(|city| u8::try_from(city).expect("20 cities fit into u8"));

        for upper in (1..CITIES).rev() {
            order.swap(upper, below(rng, upper + 1));
        }

        Self { order }
    }

    /// Returns the grid coordinates of the city visited at `position`.
    fn at(&self, position: usize) -> (f64, f64) {
        let city = usize::from(self.order[position % CITIES]);
        let column = u8::try_from(city % COLUMNS).expect("a column below five");
        let row = u8::try_from(city / COLUMNS).expect("a row below four");

        (f64::from(column), f64::from(row))
    }

    /// Returns the distance between the cities visited at two positions.
    fn leg(&self, from: usize, to: usize) -> f64 {
        let (ax, ay) = self.at(from);
        let (bx, by) = self.at(to);

        (ax - bx).hypot(ay - by)
    }

    /// Returns `true` if every city is visited exactly once.
    pub fn is_round_trip(&self) -> bool {
        (0..CITIES).all(|city| {
            self.order
                .iter()
                .filter(|&&visited| usize::from(visited) == city)
                .count()
                == 1
        })
    }
}

impl ReversibleProblem for Tour {
    type Move = Reversal;
    type Undo = Reversal;
    type Energy = f64;

    /// Returns the length of the round trip, summed over all legs.
    fn energy(&self) -> f64 {
        (0..CITIES)
            .map(|position| self.leg(position, position + 1))
            .sum()
    }

    /// Returns the length change of a reversal from the four legs it touches.
    fn evaluate(&self, reversal: &Reversal) -> Evaluation<f64> {
        let Reversal { first, last } = *reversal;
        let before = first + CITIES - 1;
        let after = last + 1;
        let removed = self.leg(before, first) + self.leg(last, after);
        let added = self.leg(before, last) + self.leg(first, after);

        Evaluation::with_work(added - removed, 4)
    }

    fn apply(&mut self, reversal: &Reversal, _delta: f64) -> Reversal {
        self.order[reversal.first..=reversal.last].reverse();

        *reversal
    }

    fn undo(&mut self, reversal: Reversal) {
        self.order[reversal.first..=reversal.last].reverse();
    }
}

impl Snapshot for Tour {
    type Snapshot = Self;

    fn snapshot_into(&self, out: &mut Self) {
        out.order = self.order;
    }

    fn restore_from(&mut self, snapshot: &Self) {
        self.order = snapshot.order;
    }
}

/// Proposes the reversal of a uniformly chosen stretch of the tour. Symmetric.
///
/// Stretches that cover the whole tour are left out: reversing everything changes the
/// direction of travel and nothing else.
#[derive(Debug, Clone, Copy)]
pub struct TwoOpt;

impl Proposal<Tour> for TwoOpt {
    fn propose<R: Rng + ?Sized>(&mut self, _tour: &Tour, rng: &mut R) -> Reversal {
        loop {
            let (a, b) = (below(rng, CITIES), below(rng, CITIES));
            let (first, last) = (a.min(b), a.max(b));

            if first < last && last - first < CITIES - 1 {
                return Reversal { first, last };
            }
        }
    }
}

/// Draws an index below `bound` from one 64-bit word, by multiplication.
fn below<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> usize {
    let scaled = (u128::from(rng.next_u64()) * bound as u128) >> 64;

    usize::try_from(scaled).expect("the scaled word is below the bound")
}
