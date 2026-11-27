//! The layout being optimized: sizes, placements and the caches that make moves cheap.

mod delta;
mod oracle;

use rand_core::Rng;
use temper_san::{Evaluation, ReversibleProblem, Snapshot};

pub use oracle::FULL_EVALUATION_TERMS;

use crate::extremes::Extremes;
use crate::grid::Grid;
use crate::moves::Changes;
use crate::{ATLAS, Footprint, MAX_SIDE, MIN_SIDE, Move, Placement, RECTS, Size, TermsDelta};

/// 64 rectangles on a 1024 x 1024 atlas, with incremental energy evaluation.
///
/// The state proper is one [`Placement`] per rectangle. Everything else is derived from it
/// and kept in sync by [`apply`](ReversibleProblem::apply) and
/// [`undo`](ReversibleProblem::undo):
///
/// - a spatial grid of bit masks that finds the neighbors of a footprint, and
/// - the three largest right and bottom edges, which give the bounding box without a scan.
///
/// The type has a fixed size of about 3 KiB, lives wherever the caller puts it and never
/// allocates.
///
/// # Energy
///
/// `128 * overlap + 128 * overflow + bounding_area`, see [`Terms`](crate::Terms).
/// [`energy`](ReversibleProblem::energy) recomputes it from the placements alone in O(n^2)
/// and is the oracle; [`evaluate`](ReversibleProblem::evaluate) uses the caches and
/// visits only the neighbors of the rectangles a move changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Atlas {
    /// Unrotated size of every rectangle. Never changes.
    sizes: [Size; RECTS],
    /// Current placement of every rectangle. The only independent state.
    placements: [Placement; RECTS],
    /// Which rectangles touch which grid cell; always matches `placements`.
    grid: Grid,
    /// The largest right edges; always matches `placements`.
    rights: Extremes,
    /// The largest bottom edges; always matches `placements`.
    bottoms: Extremes,
}

impl Atlas {
    /// Creates a layout from sizes and placements and builds its caches.
    #[must_use]
    pub fn new(sizes: [Size; RECTS], placements: [Placement; RECTS]) -> Self {
        let mut atlas = Self {
            sizes,
            placements,
            grid: Grid::empty(),
            rights: Extremes::of([]),
            bottoms: Extremes::of([]),
        };
        atlas.rebuild_caches();

        atlas
    }

    /// Creates the benchmark instance: random sizes, scattered at random over the atlas.
    ///
    /// Sides are multiples of 8 between [`MIN_SIDE`] and [`MAX_SIDE`] pixels. The rectangles
    /// start unrotated at uniformly drawn positions, overlapping each other and the atlas
    /// edge, so the annealer has to resolve the penalties before it can compact anything.
    #[must_use]
    pub fn scattered<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let sizes = core::array::from_fn(|_| Size::new(random_side(rng), random_side(rng)));
        let placements =
            core::array::from_fn(|_| Placement::at(random_position(rng), random_position(rng)));

        Self::new(sizes, placements)
    }

    /// Returns the unrotated size of every rectangle.
    #[must_use]
    pub const fn sizes(&self) -> &[Size; RECTS] {
        &self.sizes
    }

    /// Returns the current placement of every rectangle.
    #[must_use]
    pub const fn placements(&self) -> &[Placement; RECTS] {
        &self.placements
    }

    /// Returns the pixels `rect` currently covers.
    #[must_use]
    pub const fn footprint(&self, rect: usize) -> Footprint {
        self.placements[rect].footprint(self.sizes[rect])
    }

    /// Returns the sum of all rectangle areas, a lower bound for the bounding area.
    #[must_use]
    pub fn total_area(&self) -> u64 {
        self.sizes.iter().map(|size| size.area()).sum()
    }

    /// Returns the change of each energy term that `mv` would cause.
    ///
    /// This is [`evaluate`](ReversibleProblem::evaluate) before weighting.
    #[must_use]
    pub fn delta_terms(&self, mv: &Move) -> TermsDelta {
        self.delta_of(&self.changes(mv)).0
    }

    /// Returns `true` if the grid and the edge trackers match a rebuild from the placements.
    ///
    /// Always true unless the incremental cache maintenance has a bug; meant for tests.
    #[must_use]
    pub fn caches_are_consistent(&self) -> bool {
        *self == Self::new(self.sizes, self.placements)
    }

    /// Translates a move into the placements it assigns.
    fn changes(&self, mv: &Move) -> Changes {
        match *mv {
            Move::Translate { rect, x, y } => {
                let rotated = self.placements[rect].rotated;

                Changes::one(rect, Placement { x, y, rotated })
            }
            Move::Rotate { rect } => {
                let from = self.placements[rect];
                let rotated = !from.rotated;

                Changes::one(rect, Placement { rotated, ..from })
            }
            Move::Swap { a, b } if a == b => Changes::NONE,
            Move::Swap { a, b } => {
                let (at_a, at_b) = (self.placements[a], self.placements[b]);

                Changes::two(
                    (a, at_b.with_rotation_of(at_a)),
                    (b, at_a.with_rotation_of(at_b)),
                )
            }
        }
    }

    /// Assigns the placements in `changes` and returns the ones they replace.
    ///
    /// Keeps the grid and the edge trackers in sync. The returned change set undoes the call
    /// when it is passed back in.
    fn relocate(&mut self, changes: &Changes) -> Changes {
        let mut previous = *changes;
        let mut edges_changed = false;

        for (slot, &(rect, to)) in changes.as_slice().iter().enumerate() {
            let from = self.placements[rect];
            edges_changed |= self.affects_edges(rect, from) | self.affects_edges(rect, to);

            self.grid.remove(rect, from.footprint(self.sizes[rect]));
            self.grid.insert(rect, to.footprint(self.sizes[rect]));
            self.placements[rect] = to;
            previous.set_placement(slot, from);
        }

        if edges_changed {
            self.rebuild_edges();
        }

        previous
    }

    /// Returns `true` if `rect` at `placement` is, or would become, one of the tracked edges.
    fn affects_edges(&self, rect: usize, placement: Placement) -> bool {
        let footprint = placement.footprint(self.sizes[rect]);

        self.rights.is_affected_by(rect, footprint.right)
            || self.bottoms.is_affected_by(rect, footprint.bottom)
    }

    /// Recomputes the grid and the edge trackers from the placements.
    fn rebuild_caches(&mut self) {
        self.grid = Grid::empty();

        for rect in 0..RECTS {
            self.grid.insert(rect, self.footprint(rect));
        }

        self.rebuild_edges();
    }

    /// Recomputes the largest right and bottom edges from the placements, in O(n).
    fn rebuild_edges(&mut self) {
        self.rights = Extremes::of((0..RECTS).map(|rect| self.footprint(rect).right));
        self.bottoms = Extremes::of((0..RECTS).map(|rect| self.footprint(rect).bottom));
    }
}

impl ReversibleProblem for Atlas {
    type Move = Move;
    type Undo = Undo;
    type Energy = f64;

    /// Recomputes the energy from the placements alone, see [`Atlas::terms`].
    fn energy(&self) -> f64 {
        self.terms().energy()
    }

    /// Returns the weighted energy change with the number of energy terms it visited.
    fn evaluate(&self, mv: &Move) -> Evaluation<f64> {
        let (delta, visited) = self.delta_of(&self.changes(mv));

        Evaluation::with_work(delta.energy(), visited)
    }

    fn apply(&mut self, mv: &Move, _delta: f64) -> Undo {
        let changes = self.changes(mv);

        Undo(self.relocate(&changes))
    }

    fn undo(&mut self, undo: Undo) {
        self.relocate(&undo.0);
    }
}

impl Snapshot for Atlas {
    type Snapshot = [Placement; RECTS];

    fn snapshot_into(&self, out: &mut Self::Snapshot) {
        *out = self.placements;
    }

    fn restore_from(&mut self, snapshot: &Self::Snapshot) {
        self.placements = *snapshot;
        self.rebuild_caches();
    }
}

/// What [`Atlas::apply`](ReversibleProblem::apply) remembers: the placements it replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Undo(Changes);

/// Draws a side length: a multiple of 8 between [`MIN_SIDE`] and [`MAX_SIDE`] pixels.
fn random_side<R: Rng + ?Sized>(rng: &mut R) -> u16 {
    let steps = u32::from((MAX_SIDE - MIN_SIDE) / 8) + 1;
    let step = u16::try_from(rng.next_u32() % steps).expect("a remainder below 2^16");

    MIN_SIDE + 8 * step
}

/// Draws a pixel coordinate inside the atlas.
fn random_position<R: Rng + ?Sized>(rng: &mut R) -> u16 {
    u16::try_from(rng.next_u32() % ATLAS).expect("atlas coordinates fit into u16")
}
