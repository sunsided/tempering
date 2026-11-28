//! The squad, its objective and its moves.

use temper_san::moves::{Float, Nudge, Point, Sequence, SequenceMove, Swap};
use temper_san::{Evaluation, ReversibleProblem, Snapshot};

use crate::Battlefield;
use crate::battlefield::distance;

/// Number of units in the squad.
pub const UNITS: usize = 12;

/// Number of units, as a real number for averages.
const COUNT: f64 = 12.0;

const _: () = assert!(UNITS == 12, "COUNT must match UNITS");

/// Index of the medic in the squad.
const MEDIC: usize = 2;

/// Energy per enemy that threatens a unit in the open.
const EXPOSURE: f64 = 4.0;

/// Share of the threat that reaches a unit in cover.
const COVERED: f64 = 0.5;

/// Energy of a shooter that sees no enemy.
const BLIND: f64 = 6.0;

/// Reward per tile of distance between a sniper and the nearest enemy, up to the range.
const STANDOFF: f64 = 0.3;

/// Longest standoff that is still rewarded, in tiles.
const STANDOFF_CAP: f64 = 11.0;

/// Units closer than this many tiles crowd each other.
const MIN_SPACING: f64 = 2.0;

/// Energy per squared tile of crowding.
const CROWDING: f64 = 10.0;

/// Energy per squared tile of spread around the centre of the squad.
const COHESION: f64 = 0.05;

/// Energy per squared tile between the medic and the centre of the squad.
const MEDIC_OFFSET: f64 = 0.3;

/// Energy of a unit inside a wall.
const IN_WALL: f64 = 100.0;

/// What a unit does, by its index in the squad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unit {
    /// Units 0 and 1: shoot from far away.
    Sniper,
    /// Unit 2: stays central and safe.
    Medic,
    /// Units 3 to 11: hold the line.
    Rifleman,
}

impl Unit {
    /// Returns the role of unit `index`.
    #[must_use]
    pub const fn of(index: usize) -> Self {
        match index {
            0 | 1 => Self::Sniper,
            MEDIC => Self::Medic,
            _ => Self::Rifleman,
        }
    }

    /// Returns the letter that marks the role on a map.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Sniper => 'S',
            Self::Medic => 'M',
            Self::Rifleman => 'R',
        }
    }
}

/// A change of the formation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FormationMove {
    /// Move one coordinate of one unit: coordinate `2u` is the column of unit `u`,
    /// `2u + 1` its row.
    Nudge(Nudge<f64>),
    /// Exchange the positions of two units.
    Swap(Swap),
}

impl From<Nudge<f64>> for FormationMove {
    fn from(mv: Nudge<f64>) -> Self {
        Self::Nudge(mv)
    }
}

impl From<Swap> for FormationMove {
    fn from(mv: Swap) -> Self {
        Self::Swap(mv)
    }
}

impl FormationMove {
    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        match self {
            Self::Nudge(nudge) => Self::Nudge(nudge.inverse()),
            Self::Swap(swap) => Self::Swap(*swap),
        }
    }
}

/// The terms of the objective, for reporting and for tests.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Report {
    /// Sum of the threats on all units, cover and the medic's weight included.
    pub exposure: f64,
    /// Snipers and riflemen that see no enemy.
    pub blind_shooters: u32,
    /// Pairs of units closer than two tiles.
    pub crowded_pairs: u32,
    /// Root-mean-square distance of the units from the centre of the squad, in tiles.
    pub spread: f64,
    /// Distance of the medic from the centre of the squad, in tiles.
    pub medic_offset: f64,
    /// Units inside a wall.
    pub in_walls: u32,
}

/// The running sums that make the cohesion terms constant-time to update.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sums {
    /// Sum of all positions.
    position: [f64; 2],
    /// Sum of the squared lengths of all positions.
    square: f64,
}

impl Sums {
    /// Computes the sums of `positions` from scratch.
    fn of(positions: &[[f64; 2]; UNITS]) -> Self {
        positions.iter().fold(
            Self {
                position: [0.0; 2],
                square: 0.0,
            },
            |sums, p| Self {
                position: [sums.position[0] + p[0], sums.position[1] + p[1]],
                square: sums.square + p[0] * p[0] + p[1] * p[1],
            },
        )
    }

    /// Returns the sums after the unit at `from` moved to `to`.
    fn moved(self, from: [f64; 2], to: [f64; 2]) -> Self {
        Self {
            position: [
                self.position[0] - from[0] + to[0],
                self.position[1] - from[1] + to[1],
            ],
            square: self.square - (from[0] * from[0] + from[1] * from[1])
                + to[0] * to[0]
                + to[1] * to[1],
        }
    }

    /// Returns the centre of the squad.
    fn centre(self) -> [f64; 2] {
        [self.position[0] / COUNT, self.position[1] / COUNT]
    }

    /// Returns `Σ |pᵢ − c|²`, the squared spread around the centre.
    fn spread(self) -> f64 {
        let [x, y] = self.position;

        (self.square - (x * x + y * y) / COUNT).max(0.0)
    }
}

/// Twelve units at continuous positions on a [`Battlefield`].
///
/// Positions are in tile coordinates: the unit at `[x, y]` stands on tile
/// `(floor(x), floor(y))`. The formation is a [`Point`] with 24 coordinates for the
/// continuous nudges and a [`Sequence`] of twelve units for swaps.
#[derive(Debug, Clone, PartialEq)]
pub struct Formation<'b> {
    /// The battlefield and its fields.
    field: &'b Battlefield,
    /// Position of every unit.
    positions: [[f64; 2]; UNITS],
    /// Running sums of the positions, recomputed after every move.
    sums: Sums,
}

impl<'b> Formation<'b> {
    /// Places the squad in a block of four by three in the bottom-left corner.
    #[must_use]
    pub fn new(field: &'b Battlefield) -> Self {
        let positions = core::array::from_fn(|unit| {
            let column = [0.0, 1.0, 2.0, 3.0][unit % 4];
            let row = [0.0, 1.0, 2.0][unit / 4];

            [1.5 + column, 20.5 + row]
        });

        Self {
            field,
            positions,
            sums: Sums::of(&positions),
        }
    }

    /// Returns the position of every unit.
    #[must_use]
    pub const fn positions(&self) -> &[[f64; 2]; UNITS] {
        &self.positions
    }

    /// Returns the battlefield.
    #[must_use]
    pub const fn field(&self) -> &'b Battlefield {
        self.field
    }

    /// Returns the terms of the objective.
    #[must_use]
    pub fn report(&self) -> Report {
        let centre = self.sums.centre();
        let mut report = Report {
            spread: Float::sqrt(self.sums.spread() / COUNT),
            medic_offset: distance(self.positions[MEDIC], centre),
            ..Report::default()
        };

        for (unit, &position) in self.positions.iter().enumerate() {
            let tile = Battlefield::tile(position);
            report.exposure += self.exposure(unit, tile);
            report.blind_shooters +=
                u32::from(Unit::of(unit) != Unit::Medic && self.field.sight(tile) == 0);
            report.in_walls += u32::from(self.field.is_wall(tile));
        }

        report.crowded_pairs = pairs()
            .filter(|&(a, b)| distance(self.positions[a], self.positions[b]) < MIN_SPACING)
            .fold(0, |count, _| count + 1);

        report
    }

    /// Returns the threat on `unit` standing on `tile`.
    fn exposure(&self, unit: usize, tile: usize) -> f64 {
        let cover = if self.field.has_cover(tile) {
            COVERED
        } else {
            1.0
        };
        let weight = if Unit::of(unit) == Unit::Medic {
            2.0
        } else {
            1.0
        };

        EXPOSURE * f64::from(self.field.threat(tile)) * cover * weight
    }

    /// Returns the energy terms of `unit` alone at `position`: exposure, sight, standoff
    /// and walls.
    fn unit_energy(&self, unit: usize, position: [f64; 2]) -> f64 {
        let tile = Battlefield::tile(position);
        let role = Unit::of(unit);
        let blind = role != Unit::Medic && self.field.sight(tile) == 0;
        let standoff = if role == Unit::Sniper {
            STANDOFF * self.field.nearest_enemy(position).min(STANDOFF_CAP)
        } else {
            0.0
        };
        let wall = if self.field.is_wall(tile) {
            IN_WALL
        } else {
            0.0
        };

        self.exposure(unit, tile) + if blind { BLIND } else { 0.0 } - standoff + wall
    }

    /// Returns the energy of the squad as a whole: cohesion and the medic's offset.
    fn squad_energy(sums: Sums, medic: [f64; 2]) -> f64 {
        let centre = sums.centre();
        let (dx, dy) = (medic[0] - centre[0], medic[1] - centre[1]);
        let offset = dx * dx + dy * dy;

        COHESION * sums.spread() + MEDIC_OFFSET * offset
    }

    /// Returns the energy of a nudge of one coordinate.
    fn nudge_delta(&self, nudge: &Nudge<f64>) -> f64 {
        let unit = nudge.index / 2;
        let from = self.positions[unit];
        let mut to = from;
        to[nudge.index % 2] = nudge.to;

        let local = self.unit_energy(unit, to) - self.unit_energy(unit, from);
        let crowding: f64 = (0..UNITS)
            .filter(|&other| other != unit)
            .map(|other| {
                crowding(to, self.positions[other]) - crowding(from, self.positions[other])
            })
            .sum();

        let sums = self.sums.moved(from, to);
        let medic = if unit == MEDIC {
            to
        } else {
            self.positions[MEDIC]
        };
        let squad =
            Self::squad_energy(sums, medic) - Self::squad_energy(self.sums, self.positions[MEDIC]);

        local + crowding + squad
    }

    /// Returns the energy change of exchanging the positions of two units.
    ///
    /// The set of positions stays the same, so crowding and cohesion do not change.
    fn swap_delta(&self, swap: &Swap) -> f64 {
        let (a, b) = (swap.first(), swap.second());
        let (pa, pb) = (self.positions[a], self.positions[b]);
        let local = self.unit_energy(a, pb) + self.unit_energy(b, pa)
            - self.unit_energy(a, pa)
            - self.unit_energy(b, pb);
        let medic = if a == MEDIC {
            pb
        } else if b == MEDIC {
            pa
        } else {
            self.positions[MEDIC]
        };

        local + Self::squad_energy(self.sums, medic)
            - Self::squad_energy(self.sums, self.positions[MEDIC])
    }

    /// Applies `mv` and recomputes the running sums from scratch, so they never drift.
    fn apply_move(&mut self, mv: &FormationMove) {
        match mv {
            FormationMove::Nudge(nudge) => {
                self.positions[nudge.index / 2][nudge.index % 2] = nudge.to;
            }
            FormationMove::Swap(swap) => swap.apply(&mut self.positions),
        }

        self.sums = Sums::of(&self.positions);
    }
}

/// Returns the crowding energy of two positions.
fn crowding(a: [f64; 2], b: [f64; 2]) -> f64 {
    let gap = (MIN_SPACING - distance(a, b)).max(0.0);

    CROWDING * gap * gap
}

/// Returns every unordered pair of units.
fn pairs() -> impl Iterator<Item = (usize, usize)> {
    (0..UNITS).flat_map(|a| (a + 1..UNITS).map(move |b| (a, b)))
}

impl Point<f64> for Formation<'_> {
    fn dimension(&self) -> usize {
        2 * UNITS
    }

    fn coordinate(&self, index: usize) -> f64 {
        self.positions[index / 2][index % 2]
    }
}

impl Sequence for Formation<'_> {
    fn sequence_len(&self) -> usize {
        UNITS
    }
}

impl ReversibleProblem for Formation<'_> {
    type Move = FormationMove;
    type Undo = FormationMove;
    type Energy = f64;

    fn energy(&self) -> f64 {
        let units: f64 = (0..UNITS)
            .map(|unit| self.unit_energy(unit, self.positions[unit]))
            .sum();
        let crowded: f64 = pairs()
            .map(|(a, b)| crowding(self.positions[a], self.positions[b]))
            .sum();

        units + crowded + Self::squad_energy(self.sums, self.positions[MEDIC])
    }

    fn evaluate(&self, mv: &FormationMove) -> Evaluation<f64> {
        match mv {
            FormationMove::Nudge(nudge) => {
                Evaluation::with_work(self.nudge_delta(nudge), UNITS as u64 + 3)
            }
            FormationMove::Swap(swap) => Evaluation::with_work(self.swap_delta(swap), 6),
        }
    }

    fn apply(&mut self, mv: &FormationMove, _delta: f64) -> FormationMove {
        self.apply_move(mv);

        mv.inverse()
    }

    fn undo(&mut self, undo: FormationMove) {
        self.apply_move(&undo);
    }
}

impl Snapshot for Formation<'_> {
    type Snapshot = [[f64; 2]; UNITS];

    fn snapshot_into(&self, out: &mut [[f64; 2]; UNITS]) {
        *out = self.positions;
    }

    fn restore_from(&mut self, snapshot: &[[f64; 2]; UNITS]) {
        self.positions = *snapshot;
        self.sums = Sums::of(&self.positions);
    }
}
