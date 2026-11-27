//! Axis-aligned room rectangles on the dungeon grid and the distances between them.

/// Side length of the square dungeon grid, in cells.
pub const GRID: i32 = 128;

/// Width of the wall strip every room carries on its right and bottom side, in cells.
///
/// Two rooms whose footprints do not overlap are therefore separated by at least one cell of
/// wall.
pub const WALL: i32 = 1;

/// A room rectangle: the top-left cell and the size of the walkable floor.
///
/// All pairwise terms work on the *footprint*, the floor plus [`WALL`] cells to the right and
/// below. Coordinates are signed and may leave the grid; the boundary term of the energy
/// pulls such rooms back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    /// Column of the leftmost floor cell.
    pub x: i32,
    /// Row of the topmost floor cell.
    pub y: i32,
    /// Floor width in cells. Positive.
    pub w: i32,
    /// Floor height in cells. Positive.
    pub h: i32,
}

impl Rect {
    /// Creates a rectangle from its top-left cell and floor size.
    #[must_use]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    /// Returns the first column right of the footprint.
    #[must_use]
    pub const fn right(&self) -> i32 {
        self.x + self.w + WALL
    }

    /// Returns the first row below the footprint.
    #[must_use]
    pub const fn bottom(&self) -> i32 {
        self.y + self.h + WALL
    }

    /// Returns the rectangle moved by `(dx, dy)` cells.
    #[must_use]
    pub const fn translated(&self, dx: i32, dy: i32) -> Self {
        Self::new(self.x + dx, self.y + dy, self.w, self.h)
    }

    /// Returns the rectangle turned by a quarter around its top-left cell.
    ///
    /// Width and height trade places. Rotating twice gives the original rectangle.
    #[must_use]
    pub const fn rotated(&self) -> Self {
        Self::new(self.x, self.y, self.h, self.w)
    }

    /// Returns the number of cells the footprints of `self` and `other` share.
    #[must_use]
    pub fn overlap_cells(&self, other: &Self) -> i32 {
        let width = self.right().min(other.right()) - self.x.max(other.x);
        let height = self.bottom().min(other.bottom()) - self.y.max(other.y);

        width.max(0) * height.max(0)
    }

    /// Returns the length of the shortest L-shaped corridor between the two footprints.
    ///
    /// This is the Manhattan distance between the footprints: zero if they touch or overlap.
    #[must_use]
    pub fn gap(&self, other: &Self) -> i32 {
        let horizontal = self.x.max(other.x) - self.right().min(other.right());
        let vertical = self.y.max(other.y) - self.bottom().min(other.bottom());

        horizontal.max(0) + vertical.max(0)
    }

    /// Returns the number of footprint cells that lie outside the grid.
    #[must_use]
    pub fn outside_cells(&self) -> i32 {
        let width = self.right().min(GRID) - self.x.max(0);
        let height = self.bottom().min(GRID) - self.y.max(0);
        let footprint = (self.w + WALL) * (self.h + WALL);

        footprint - width.max(0) * height.max(0)
    }

    /// Returns `true` if the floor of the room contains the cell `(x, y)`.
    #[must_use]
    pub const fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

#[cfg(test)]
mod tests {
    use super::Rect;

    /// Footprints include the wall strip, so rooms one cell apart do not overlap but touch.
    #[test]
    fn wall_strip_separates_neighbors() {
        let left = Rect::new(10, 10, 4, 4);
        let touching = Rect::new(15, 10, 4, 4);
        let stacked = Rect::new(14, 10, 4, 4);

        assert_eq!(left.overlap_cells(&touching), 0);
        assert_eq!(left.gap(&touching), 0);
        assert_eq!(left.overlap_cells(&stacked), 5);
    }

    /// The gap is the Manhattan distance between footprints and is symmetric.
    #[test]
    fn gap_is_manhattan_and_symmetric() {
        let a = Rect::new(0, 0, 4, 4);
        let b = Rect::new(10, 12, 3, 3);

        assert_eq!(a.gap(&b), 5 + 7);
        assert_eq!(b.gap(&a), 12);
    }

    /// Cells outside the grid are counted, including for rooms that left it entirely.
    #[test]
    fn outside_cells_cover_partial_and_full_exits() {
        assert_eq!(Rect::new(0, 0, 4, 4).outside_cells(), 0);
        assert_eq!(Rect::new(-2, 0, 4, 4).outside_cells(), 10);
        assert_eq!(Rect::new(124, 124, 4, 4).outside_cells(), 9);
        assert_eq!(Rect::new(-50, -50, 4, 4).outside_cells(), 25);
    }

    /// Rotating twice is the identity, which makes the rotate move its own inverse.
    #[test]
    fn rotation_is_an_involution() {
        let rect = Rect::new(3, 4, 5, 9);

        assert_eq!(rect.rotated(), Rect::new(3, 4, 9, 5));
        assert_eq!(rect.rotated().rotated(), rect);
    }
}
