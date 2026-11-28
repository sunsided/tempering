//! The placement problem: which cell each zone of the level occupies.

use temper_san::moves::{Sequence, SequenceMove};
use temper_san::{Evaluation, ReversibleProblem, Snapshot};

use crate::{Maze, ZoneMove};

/// Number of zones placed on the maze.
pub const ZONES: usize = 10;

/// What a zone is, by its index in the placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// Where the player starts. Zone 0.
    Entrance,
    /// Where the level ends. Zone 1.
    Exit,
    /// Opens the door. Zone 2.
    Key,
    /// Blocks the path to the exit until the key is found. Zone 3.
    Door,
    /// Something worth a detour. Zones 4 to 6.
    Treasure,
    /// Where monsters come from. Zones 7 to 9.
    Spawner,
}

impl Role {
    /// Returns the role of zone `zone`.
    #[must_use]
    pub const fn of(zone: usize) -> Self {
        match zone {
            0 => Self::Entrance,
            1 => Self::Exit,
            2 => Self::Key,
            3 => Self::Door,
            4..=6 => Self::Treasure,
            _ => Self::Spawner,
        }
    }

    /// Returns the letter that marks the role on a map.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Entrance => 'E',
            Self::Exit => 'X',
            Self::Key => 'k',
            Self::Door => 'D',
            Self::Treasure => 'T',
            Self::Spawner => 's',
        }
    }
}

/// Zone indices of the treasures.
const TREASURES: core::ops::Range<usize> = 4..7;

/// Zone indices of the spawners.
const SPAWNERS: core::ops::Range<usize> = 7..10;

/// Penalty of a broken rule that makes the level unplayable.
const HARD: u32 = 200;

/// Penalty of a broken rule that makes the level worse but still playable.
const SOFT: u32 = 30;

/// Spawners closer to the entrance than this many steps are penalized.
const SAFE_START: u16 = 6;

/// Spawners closer to each other than this many steps are penalized.
const SPAWNER_SPACING: u16 = 3;

/// The terms of the objective, for reporting and for tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Report {
    /// Steps from the entrance to the exit.
    pub main_path: u16,
    /// Extra steps the key adds to the main path, there and back halved.
    pub key_detour: u16,
    /// Smallest distance between two treasures.
    pub treasure_spread: u16,
    /// Sum over spawners of the distance to the nearest treasure.
    pub guard_distance: u32,
    /// Broken hard rules: door off the main path, key behind the door.
    pub hard_violations: u32,
    /// Broken soft rules: door at an end, treasure not in a dead end, spawner near the
    /// entrance, spawners bunched up.
    pub soft_violations: u32,
}

impl Report {
    /// Returns the energy of the report: lower is better.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let penalties = f64::from(self.hard_violations * HARD + self.soft_violations * SOFT);
        let rewards = 3.0 * f64::from(self.main_path)
            + 2.0 * f64::from(self.key_detour.min(8))
            + f64::from(self.treasure_spread.min(20));

        penalties + f64::from(self.guard_distance) - rewards
    }
}

/// The cells of the ten zones of a level, on a maze of `N` cells.
///
/// Zone `i` has role [`Role::of(i)`](Role::of) and sits on cell `cells[i]`. No two zones
/// share a cell; every move keeps it that way. The zones are a
/// [`Sequence`] of cells, so a [`Swap`](temper_san::moves::Swap) exchanges the cells of two
/// zones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Zones<'m, const N: usize> {
    /// The maze the zones are placed on.
    maze: &'m Maze<N>,
    /// Cell of each zone. Pairwise distinct, each below `N`.
    cells: [u16; ZONES],
}

impl<'m, const N: usize> Zones<'m, N> {
    /// Places the zones on the first ten cells, in order.
    ///
    /// # Panics
    ///
    /// Panics if the maze has fewer than ten cells.
    #[must_use]
    pub fn new(maze: &'m Maze<N>) -> Self {
        assert!(N >= ZONES, "the maze must have a cell for every zone");

        Self {
            maze,
            cells: core::array::from_fn(|zone| u16::try_from(zone).expect("ten fits u16")),
        }
    }

    /// Returns the maze.
    #[must_use]
    pub const fn maze(&self) -> &'m Maze<N> {
        self.maze
    }

    /// Returns the cell of every zone.
    #[must_use]
    pub const fn cells(&self) -> &[u16; ZONES] {
        &self.cells
    }

    /// Returns the zone on `cell`, if any.
    #[must_use]
    pub fn zone_at(&self, cell: usize) -> Option<usize> {
        self.cells
            .iter()
            .position(|&occupied| usize::from(occupied) == cell)
    }

    /// Returns the terms of the objective for the current placement.
    #[must_use]
    pub fn report(&self) -> Report {
        report(self.maze, &self.cells)
    }

    /// Returns the cells after `mv`, without changing the placement.
    fn moved(&self, mv: &ZoneMove) -> [u16; ZONES] {
        let mut cells = self.cells;
        mv.apply_to(&mut cells);

        cells
    }
}

/// Returns the terms of the objective for zones on `cells`.
fn report<const N: usize>(maze: &Maze<N>, cells: &[u16; ZONES]) -> Report {
    let at = |zone: usize| usize::from(cells[zone]);
    let distance = |a: usize, b: usize| maze.distance(at(a), at(b));
    let (entrance, exit, key, door) = (0, 1, 2, 3);

    let door_on_path = maze.lies_between(at(entrance), at(door), at(exit));
    let key_behind_door = maze.lies_between(at(entrance), at(door), at(key));
    let door_at_end = distance(entrance, door) < 3 || distance(door, exit) < 3;
    let detour = (distance(entrance, key) + distance(key, exit))
        .saturating_sub(distance(entrance, exit))
        / 2;

    Report {
        main_path: distance(entrance, exit),
        key_detour: detour,
        treasure_spread: treasure_spread(&distance),
        guard_distance: SPAWNERS
            .map(|spawner| u32::from(nearest_treasure(&distance, spawner)))
            .sum(),
        hard_violations: u32::from(!door_on_path) + u32::from(key_behind_door),
        soft_violations: u32::from(door_at_end) + soft_placement(maze, cells, &distance),
    }
}

/// Returns the smallest distance between two treasures.
fn treasure_spread(distance: &impl Fn(usize, usize) -> u16) -> u16 {
    TREASURES
        .flat_map(|a| TREASURES.filter(move |&b| b > a).map(move |b| (a, b)))
        .map(|(a, b)| distance(a, b))
        .min()
        .unwrap_or(0)
}

/// Returns the distance from `spawner` to the nearest treasure.
fn nearest_treasure(distance: &impl Fn(usize, usize) -> u16, spawner: usize) -> u16 {
    TREASURES
        .map(|treasure| distance(spawner, treasure))
        .min()
        .unwrap_or(0)
}

/// Counts treasures off dead ends, spawners near the entrance and bunched spawners.
fn soft_placement<const N: usize>(
    maze: &Maze<N>,
    cells: &[u16; ZONES],
    distance: &impl Fn(usize, usize) -> u16,
) -> u32 {
    let off_dead_end = TREASURES
        .filter(|&treasure| maze.degree(usize::from(cells[treasure])) != 1)
        .count();
    let near_entrance = SPAWNERS
        .filter(|&spawner| distance(0, spawner) < SAFE_START)
        .count();
    let bunched = SPAWNERS
        .flat_map(|a| SPAWNERS.filter(move |&b| b > a).map(move |b| (a, b)))
        .filter(|&(a, b)| distance(a, b) < SPAWNER_SPACING)
        .count();

    u32::try_from(off_dead_end + near_entrance + bunched).expect("at most twelve violations")
}

impl<const N: usize> Sequence for Zones<'_, N> {
    fn sequence_len(&self) -> usize {
        ZONES
    }
}

impl<const N: usize> ReversibleProblem for Zones<'_, N> {
    type Move = ZoneMove;
    type Undo = ZoneMove;
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.report().energy()
    }

    /// Scores the placement after the move from scratch: the objective has about a
    /// hundred terms, each a table lookup, and none of them touches the maze cells.
    fn evaluate(&self, mv: &ZoneMove) -> Evaluation<f64> {
        let after = report(self.maze, &self.moved(mv)).energy();

        Evaluation::with_work(after - self.energy(), (ZONES * ZONES) as u64)
    }

    fn apply(&mut self, mv: &ZoneMove, _delta: f64) -> ZoneMove {
        mv.apply_to(&mut self.cells);

        mv.inverse()
    }

    fn undo(&mut self, undo: ZoneMove) {
        undo.apply_to(&mut self.cells);
    }
}

impl<const N: usize> Snapshot for Zones<'_, N> {
    type Snapshot = [u16; ZONES];

    fn snapshot_into(&self, out: &mut [u16; ZONES]) {
        *out = self.cells;
    }

    fn restore_from(&mut self, snapshot: &[u16; ZONES]) {
        self.cells = *snapshot;
    }
}

impl ZoneMove {
    /// Applies the move to the zone cells.
    pub(crate) fn apply_to(&self, cells: &mut [u16; ZONES]) {
        match *self {
            Self::Swap(swap) => swap.apply(cells),
            Self::Place { zone, to, .. } => cells[zone] = to,
        }
    }
}
