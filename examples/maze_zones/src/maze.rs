//! The topology of a grid maze and its all-pairs path distances.

use temper_san::Error;

/// One of the four directions out of a grid cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Towards the previous row.
    North,
    /// Towards the next column.
    East,
    /// Towards the next row.
    South,
    /// Towards the previous column.
    West,
}

impl Direction {
    /// All four directions, clockwise from north.
    pub const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];

    /// Returns the bit of this direction in an exit mask.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::North => 1,
            Self::East => 2,
            Self::South => 4,
            Self::West => 8,
        }
    }
}

/// A connected maze of `N` cells on a grid, with the path distance between every pair.
///
/// Cell `y · width + x` is the cell in column `x` of row `y`. Building the maze runs one
/// breadth-first search per cell into a fixed-size queue; afterwards every distance is a
/// table lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Maze<const N: usize> {
    /// Number of columns. Divides `N`.
    width: usize,
    /// Open directions of every cell, as a mask of [`Direction::bit`].
    exits: [u8; N],
    /// `distances[a][b]` is the number of steps from cell `a` to cell `b`.
    distances: [[u16; N]; N],
}

impl<const N: usize> Maze<N> {
    /// Creates the maze from the open directions of every cell.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `width` does not divide `N`, `N` exceeds
    /// `u16::MAX`, an opening leads off the grid or is not matched by the neighbour, or a
    /// cell cannot be reached from the first one.
    pub fn new(width: usize, exits: [u8; N]) -> Result<Self, Error> {
        let shaped = width > 0 && N % width == 0 && N > 0 && u16::try_from(N).is_ok();

        if !shaped {
            return Err(Error::InvalidParameter);
        }

        let mut maze = Self {
            width,
            exits,
            distances: [[u16::MAX; N]; N],
        };

        if !maze.openings_match() {
            return Err(Error::InvalidParameter);
        }

        for source in 0..N {
            maze.search_from(source);
        }

        if maze.distances[0].contains(&u16::MAX) {
            return Err(Error::InvalidParameter);
        }

        Ok(maze)
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn height(&self) -> usize {
        N / self.width
    }

    /// Returns the number of steps between two cells.
    #[must_use]
    pub const fn distance(&self, a: usize, b: usize) -> u16 {
        self.distances[a][b]
    }

    /// Returns `true` if `cell` is open towards `direction`.
    #[must_use]
    pub const fn is_open(&self, cell: usize, direction: Direction) -> bool {
        self.exits[cell] & direction.bit() != 0
    }

    /// Returns the number of open directions of `cell`; one for a dead end.
    #[must_use]
    pub const fn degree(&self, cell: usize) -> u32 {
        self.exits[cell].count_ones()
    }

    /// Returns `true` if `via` lies on a shortest path from `a` to `b`.
    ///
    /// In a perfect maze there is only one path, so this is "on the path".
    #[must_use]
    pub const fn lies_between(&self, a: usize, via: usize, b: usize) -> bool {
        self.distance(a, via) as u32 + self.distance(via, b) as u32 == self.distance(a, b) as u32
    }

    /// Returns the cell next to `cell` towards `direction`, if it is on the grid.
    #[must_use]
    pub const fn neighbour(&self, cell: usize, direction: Direction) -> Option<usize> {
        let (x, y) = (cell % self.width, cell / self.width);

        match direction {
            Direction::North if y > 0 => Some(cell - self.width),
            Direction::South if y + 1 < N / self.width => Some(cell + self.width),
            Direction::West if x > 0 => Some(cell - 1),
            Direction::East if x + 1 < self.width => Some(cell + 1),
            _ => None,
        }
    }

    /// Returns the direction that leads back.
    const fn opposite(direction: Direction) -> Direction {
        match direction {
            Direction::North => Direction::South,
            Direction::South => Direction::North,
            Direction::East => Direction::West,
            Direction::West => Direction::East,
        }
    }

    /// Returns `true` if every opening leads onto the grid and is open from both sides.
    fn openings_match(&self) -> bool {
        (0..N).all(|cell| {
            Direction::ALL.iter().all(|&direction| {
                if !self.is_open(cell, direction) {
                    return true;
                }

                self.neighbour(cell, direction)
                    .is_some_and(|next| self.is_open(next, Self::opposite(direction)))
            })
        })
    }

    /// Fills the distances from `source` by breadth-first search.
    fn search_from(&mut self, source: usize) {
        let mut queue = [0_u16; N];
        let (mut head, mut tail) = (0, 1);
        queue[0] = u16::try_from(source).expect("cell indices fit u16, checked in new");
        self.distances[source][source] = 0;

        while head < tail {
            let cell = usize::from(queue[head]);
            head += 1;
            let next_distance = self.distances[source][cell] + 1;

            for direction in Direction::ALL {
                let Some(next) = self
                    .neighbour(cell, direction)
                    .filter(|_| self.is_open(cell, direction))
                else {
                    continue;
                };

                if self.distances[source][next] == u16::MAX {
                    self.distances[source][next] = next_distance;
                    queue[tail] =
                        u16::try_from(next).expect("cell indices fit u16, checked in new");
                    tail += 1;
                }
            }
        }
    }
}
