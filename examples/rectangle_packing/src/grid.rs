//! A uniform grid of bit masks that finds the rectangles near a footprint.

use crate::{ATLAS, Footprint, RECTS};

/// Edge length of one grid cell in pixels.
const CELL: u32 = 64;

/// Number of cells along each side of the atlas.
const CELLS: usize = (ATLAS / CELL) as usize;

const _: () = assert!(
    RECTS <= 64,
    "one bit per rectangle must fit into a u64 cell mask"
);
const _: () = assert!(ATLAS % CELL == 0, "cells must tile the atlas exactly");

/// A set of rectangle indices, one bit per rectangle.
pub type Mask = u64;

/// Returns the mask that contains only `rect`.
pub const fn bit(rect: usize) -> Mask {
    1 << rect
}

/// The broad phase of overlap detection: which rectangles touch which cell.
///
/// Every cell stores a [`Mask`] of the rectangles whose footprint intersects it. A query ORs
/// the masks of the cells under a footprint, which yields every rectangle that can possibly
/// overlap it and usually only a handful of them. The whole structure is 2 KiB and never
/// grows.
///
/// Footprints that reach past the atlas are filed under the outermost cells. Insertion and
/// query clamp the same way, so the candidates stay a superset of the true overlaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// The occupancy masks, indexed by cell row, then cell column.
    cells: [[Mask; CELLS]; CELLS],
}

impl Grid {
    /// Creates a grid without any rectangle in it.
    pub const fn empty() -> Self {
        Self {
            cells: [[0; CELLS]; CELLS],
        }
    }

    /// Files `rect` under every cell that `footprint` intersects.
    pub fn insert(&mut self, rect: usize, footprint: Footprint) {
        let (columns, rows) = cell_span(footprint);

        for row in &mut self.cells[rows.0..=rows.1] {
            for cell in &mut row[columns.0..=columns.1] {
                *cell |= bit(rect);
            }
        }
    }

    /// Removes `rect` from every cell that `footprint` intersects.
    ///
    /// `footprint` must be the one `rect` was inserted with.
    pub fn remove(&mut self, rect: usize, footprint: Footprint) {
        let (columns, rows) = cell_span(footprint);

        for row in &mut self.cells[rows.0..=rows.1] {
            for cell in &mut row[columns.0..=columns.1] {
                *cell &= !bit(rect);
            }
        }
    }

    /// Returns every rectangle filed under a cell that `footprint` intersects.
    ///
    /// The result is a superset of the rectangles that overlap `footprint`.
    pub fn candidates(&self, footprint: Footprint) -> Mask {
        let (columns, rows) = cell_span(footprint);

        self.cells[rows.0..=rows.1]
            .iter()
            .flat_map(|row| &row[columns.0..=columns.1])
            .fold(0, |mask, cell| mask | cell)
    }
}

/// Returns the inclusive cell ranges `(first, last)` a footprint covers, columns then rows.
fn cell_span(footprint: Footprint) -> ((usize, usize), (usize, usize)) {
    let columns = (cell_of(footprint.left), cell_of(footprint.right - 1));
    let rows = (cell_of(footprint.top), cell_of(footprint.bottom - 1));

    (columns, rows)
}

/// Returns the cell index of a pixel coordinate, clamped to the outermost cell.
fn cell_of(pixel: u32) -> usize {
    ((pixel / CELL) as usize).min(CELLS - 1)
}

/// Iterates over the rectangle indices in a mask, lowest first.
pub fn members(mut mask: Mask) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }

        let rect = mask.trailing_zeros() as usize;
        mask &= mask - 1;

        Some(rect)
    })
}
