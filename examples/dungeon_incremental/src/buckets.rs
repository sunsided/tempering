//! The spatial index that tells a move which rooms it can possibly interact with.

use crate::ROOMS;
use crate::geometry::{GRID, Rect};

/// Side length of one bucket in cells, as a shift: buckets are 16 by 16 cells.
const BUCKET_SHIFT: u32 = 4;

/// Number of buckets along one side of the grid.
const SIDE: usize = (GRID >> BUCKET_SHIFT) as usize;

/// Index of the last bucket along one side, as a coordinate.
const LAST: i32 = (GRID >> BUCKET_SHIFT) - 1;

/// A range of buckets along one axis, both ends inclusive.
type Span = (usize, usize);

/// A coarse grid of room sets: bucket `(column, row)` holds every room whose footprint
/// touches it.
///
/// Each bucket is one `u32` with one bit per room, so the whole index is 64 words, lives
/// inline in the dungeon and never allocates. A query ORs the buckets under a region
/// together and returns a superset of the rooms that intersect it; callers then test the
/// exact geometry of those few candidates only.
///
/// Rooms may leave the grid. Bucket coordinates are clamped, so everything outside is filed
/// under the nearest border bucket. Clamping is monotone, which keeps the superset property:
/// two regions that intersect anywhere still share a bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buckets {
    /// Room sets in row-major order; bit `r` of a word is set if room `r` touches the bucket.
    cells: [u32; SIDE * SIDE],
}

impl Buckets {
    /// Creates an index with no rooms in it.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [0; SIDE * SIDE],
        }
    }

    /// Files `room` under every bucket its footprint `rect` touches.
    pub fn insert(&mut self, room: usize, rect: &Rect) {
        debug_assert!(room < ROOMS);

        for cell in self.cells_under(rect, 0) {
            *cell |= 1 << room;
        }
    }

    /// Removes `room` from every bucket its footprint `rect` touches.
    ///
    /// `rect` must be the rectangle the room was inserted with.
    pub fn remove(&mut self, room: usize, rect: &Rect) {
        debug_assert!(room < ROOMS);

        for cell in self.cells_under(rect, 0) {
            *cell &= !(1 << room);
        }
    }

    /// Returns a superset of the rooms whose footprint lies within `margin` cells of the
    /// footprint `rect`, measured per axis.
    ///
    /// The result includes the room that owns `rect` if it is in the index.
    #[must_use]
    pub fn query(&self, rect: &Rect, margin: i32) -> u32 {
        let (columns, rows) = spans(rect, margin);
        let mut rooms = 0;

        for row in rows.0..=rows.1 {
            for cell in &self.cells[row * SIDE + columns.0..=row * SIDE + columns.1] {
                rooms |= cell;
            }
        }

        rooms
    }

    /// Returns the buckets under the footprint `rect` grown by `margin` cells on every side.
    fn cells_under(&mut self, rect: &Rect, margin: i32) -> impl Iterator<Item = &mut u32> {
        let (columns, rows) = spans(rect, margin);

        self.cells
            .chunks_exact_mut(SIDE)
            .take(rows.1 + 1)
            .skip(rows.0)
            .flat_map(move |row| &mut row[columns.0..=columns.1])
    }
}

impl Default for Buckets {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the column and row spans of buckets under the footprint `rect` grown by `margin`.
fn spans(rect: &Rect, margin: i32) -> (Span, Span) {
    let columns = (
        bucket_of(rect.x - margin),
        bucket_of(rect.right() - 1 + margin),
    );
    let rows = (
        bucket_of(rect.y - margin),
        bucket_of(rect.bottom() - 1 + margin),
    );

    (columns, rows)
}

/// Returns the bucket coordinate of a cell coordinate, clamped to the grid.
fn bucket_of(cell: i32) -> usize {
    let clamped = (cell >> BUCKET_SHIFT).clamp(0, LAST);

    usize::try_from(clamped).expect("clamped to a non-negative range")
}

#[cfg(test)]
mod tests {
    use super::Buckets;
    use crate::geometry::Rect;

    /// A query finds rooms in the same and in adjacent buckets, but not across the map.
    #[test]
    fn query_returns_nearby_rooms_only() {
        let mut buckets = Buckets::new();
        buckets.insert(0, &Rect::new(2, 2, 6, 6));
        buckets.insert(1, &Rect::new(20, 2, 6, 6));
        buckets.insert(2, &Rect::new(100, 100, 6, 6));

        assert_eq!(buckets.query(&Rect::new(2, 2, 6, 6), 0), 0b001);
        assert_eq!(buckets.query(&Rect::new(2, 2, 6, 6), 8), 0b011);
        assert_eq!(buckets.query(&Rect::new(98, 98, 4, 4), 0), 0b100);
    }

    /// Removing a room with the rectangle it was inserted with leaves no trace.
    #[test]
    fn remove_reverts_insert() {
        let mut buckets = Buckets::new();
        let spanning = Rect::new(10, 10, 30, 30);

        buckets.insert(7, &spanning);
        buckets.remove(7, &spanning);

        assert_eq!(buckets, Buckets::new());
    }

    /// Rooms outside the grid are filed under the border and are still found from there.
    #[test]
    fn rooms_outside_the_grid_stay_findable() {
        let mut buckets = Buckets::new();
        buckets.insert(3, &Rect::new(-40, 200, 5, 5));

        assert_eq!(buckets.query(&Rect::new(-90, 300, 2, 2), 0), 1 << 3);
        assert_eq!(buckets.query(&Rect::new(0, 127, 2, 2), 0), 1 << 3);
        assert_eq!(buckets.query(&Rect::new(64, 64, 2, 2), 0), 0);
    }
}
