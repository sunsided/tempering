//! The tile map, the enemy positions and the fields precomputed from them.

use temper_san::moves::Float;

/// Columns of the map.
pub const WIDTH: usize = 24;

/// Rows of the map.
pub const HEIGHT: usize = 24;

/// Number of enemy positions.
pub const ENEMIES: usize = 4;

/// Tiles an enemy can shoot across.
const ENEMY_RANGE: f64 = 11.0;

/// Spacing of the samples along a line-of-sight ray, in tiles.
const RAY_STEP: f64 = 0.25;

/// The battlefield: `#` is a wall, `e` an enemy, `.` open ground. Row 0 is the top.
pub const LAYOUT: [&str; HEIGHT] = [
    "........................",
    "...e............e.......",
    "........................",
    "......###.......###.....",
    "......#...........#.....",
    "........................",
    "..##..........##........",
    "..#...........#.....##..",
    "...........#........#...",
    "...........#............",
    ".....##.............##..",
    "........................",
    "..#.....###.....#.......",
    "..#.............#.......",
    "..#......e.......e......",
    "........................",
    "....###......###........",
    "........................",
    "..........#.........#...",
    ".....#....#....#....#...",
    ".....#.........#........",
    "........................",
    "..###.......###......##.",
    "........................",
];

/// A tile map with walls and enemies, and its precomputed tactical fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Battlefield {
    /// `true` for a wall tile, row-major.
    walls: [bool; WIDTH * HEIGHT],
    /// Centre of each enemy tile, in tile coordinates.
    enemies: [[f64; 2]; ENEMIES],
    /// Number of enemies in range with a line of sight to each tile.
    threat: [u8; WIDTH * HEIGHT],
    /// Number of enemies each tile has a line of sight to, at any range.
    sight: [u8; WIDTH * HEIGHT],
    /// `true` if a wall is next to the tile.
    cover: [bool; WIDTH * HEIGHT],
}

impl Battlefield {
    /// Parses [`LAYOUT`] and precomputes every field.
    ///
    /// Line of sight is sampled along each ray every quarter tile: one ray per tile and
    /// enemy, about two thousand rays in all.
    ///
    /// # Panics
    ///
    /// Panics if the layout does not hold exactly [`ENEMIES`] enemies.
    #[must_use]
    pub fn new() -> Self {
        let mut walls = [false; WIDTH * HEIGHT];
        let mut enemies = [[0.0; 2]; ENEMIES];
        let mut found = 0;

        for (y, row) in LAYOUT.iter().enumerate() {
            for (x, tile) in row.bytes().enumerate() {
                walls[y * WIDTH + x] = tile == b'#';

                if tile == b'e' {
                    enemies[found] = centre(y * WIDTH + x);
                    found += 1;
                }
            }
        }

        assert_eq!(found, ENEMIES, "the layout must hold every enemy");

        let mut field = Self {
            walls,
            enemies,
            threat: [0; WIDTH * HEIGHT],
            sight: [0; WIDTH * HEIGHT],
            cover: [false; WIDTH * HEIGHT],
        };

        field.precompute();
        field
    }

    /// Returns the tile under a position, clamped to the map.
    #[must_use]
    pub fn tile(position: [f64; 2]) -> usize {
        let column = clamp_index(position[0], WIDTH);
        let row = clamp_index(position[1], HEIGHT);

        row * WIDTH + column
    }

    /// Returns `true` if `tile` is a wall.
    #[must_use]
    pub const fn is_wall(&self, tile: usize) -> bool {
        self.walls[tile]
    }

    /// Returns the number of enemies in range that can see `tile`.
    #[must_use]
    pub const fn threat(&self, tile: usize) -> u8 {
        self.threat[tile]
    }

    /// Returns the number of enemies visible from `tile`.
    #[must_use]
    pub const fn sight(&self, tile: usize) -> u8 {
        self.sight[tile]
    }

    /// Returns `true` if a wall is next to `tile`.
    #[must_use]
    pub const fn has_cover(&self, tile: usize) -> bool {
        self.cover[tile]
    }

    /// Returns the enemy positions.
    #[must_use]
    pub const fn enemies(&self) -> &[[f64; 2]; ENEMIES] {
        &self.enemies
    }

    /// Returns the distance from `position` to the nearest enemy.
    #[must_use]
    pub fn nearest_enemy(&self, position: [f64; 2]) -> f64 {
        self.enemies
            .iter()
            .map(|&enemy| distance(position, enemy))
            .fold(f64::INFINITY, f64::min)
    }

    /// Fills the threat, sight and cover fields.
    fn precompute(&mut self) {
        for tile in 0..WIDTH * HEIGHT {
            let here = centre(tile);

            for enemy in self.enemies {
                if self.line_of_sight(here, enemy) {
                    self.sight[tile] += 1;
                    self.threat[tile] += u8::from(distance(here, enemy) <= ENEMY_RANGE);
                }
            }

            self.cover[tile] = self.next_to_wall(tile);
        }
    }

    /// Returns `true` if no wall lies strictly between `from` and `to`.
    fn line_of_sight(&self, from: [f64; 2], to: [f64; 2]) -> bool {
        let length = distance(from, to);
        let samples = (length / RAY_STEP).floor();
        let (start, end) = (Self::tile(from), Self::tile(to));
        let mut sample = 1.0;

        while sample < samples {
            let t = sample / samples;
            let point = [
                from[0] + t * (to[0] - from[0]),
                from[1] + t * (to[1] - from[1]),
            ];
            let tile = Self::tile(point);

            if tile != start && tile != end && self.walls[tile] {
                return false;
            }

            sample += 1.0;
        }

        true
    }

    /// Returns `true` if one of the four neighbours of `tile` is a wall.
    fn next_to_wall(&self, tile: usize) -> bool {
        let (x, y) = (tile % WIDTH, tile / WIDTH);
        let left = x > 0 && self.walls[tile - 1];
        let right = x + 1 < WIDTH && self.walls[tile + 1];
        let up = y > 0 && self.walls[tile - WIDTH];
        let down = y + 1 < HEIGHT && self.walls[tile + WIDTH];

        left || right || up || down
    }
}

impl Default for Battlefield {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the centre of `tile` in tile coordinates.
#[expect(clippy::cast_precision_loss, reason = "tile indices are below 2^10")]
fn centre(tile: usize) -> [f64; 2] {
    [(tile % WIDTH) as f64 + 0.5, (tile / WIDTH) as f64 + 0.5]
}

/// Returns the index of the cell a coordinate falls into, clamped to `0..len`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to the map before the conversion"
)]
fn clamp_index(value: f64, len: usize) -> usize {
    let upper = f64::from(u32::try_from(len - 1).expect("map sizes fit u32"));

    Float::floor(value).clamp(0.0, upper) as usize
}

/// Returns the Euclidean distance between two points.
#[must_use]
pub(crate) fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    Float::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]))
}
