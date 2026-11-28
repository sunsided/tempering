//! The cut through the cup: a triangulated grid, with each cell either wall or liquid.
//!
//! ```text
//!   |  |              |  |   <- rim, open to the air above the liquid
//!   |  |~~~~~~~~~~~~~~|  |   <- liquid surface at FILL
//!   |W |   liquid     | W|--.
//!   |  |              |  |   )  <- handle: half a ring, porcelain like the wall
//!   |  |              |  |--'
//!   |  +--------------+  |
//!   |   bottom (wall)    |
//!   +--------------------+
//! ```
//!
//! The grid comes from [`fem_validation::grid::rectangle`] and reaches past the right wall
//! far enough to hold the handle. Cells that are neither cup nor liquid are air and dropped,
//! and so are the nodes only they used, so every node of the mesh carries heat capacity.
//! The handle follows whole grid squares, so its round edges are stepped.

use fem_validation::grid::rectangle;
use femto::Error;
use femto::mesh::MeshView;

/// Outer width of the cup in meters.
pub const WIDTH: f64 = 0.08;

/// Outer height of the cup in meters.
pub const HEIGHT: f64 = 0.10;

/// Thickness of the side walls in meters.
pub const WALL: f64 = 0.005;

/// Thickness of the bottom in meters.
pub const BOTTOM: f64 = 0.0075;

/// Height of the liquid surface above the outside of the bottom, in meters.
pub const FILL: f64 = 0.085;

/// Centre of the handle's ring, on the outside of the right wall, in meters.
pub const HANDLE_CENTRE: [f64; 2] = [WIDTH, 0.055];

/// Inner radius of the handle's ring, in meters.
pub const HANDLE_INNER: f64 = 0.021;

/// Outer radius of the handle's ring, in meters.
pub const HANDLE_OUTER: f64 = 0.03;

/// Width of the meshed grid: the cup plus room for the handle, in meters.
const GRID_WIDTH: f64 = 0.1125;

/// Grid squares across the grid: 2.5 mm squares, two across each wall.
const CELLS_WIDE: usize = 45;

/// Grid squares up the height: 2.5 mm squares, three through the bottom.
const CELLS_HIGH: usize = 40;

/// What a cell is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// The porcelain of the walls, the bottom and the handle.
    Wall,
    /// The liquid inside the cup.
    Liquid,
}

/// The meshed cut through the cup.
#[derive(Debug, Clone, PartialEq)]
pub struct Cup {
    /// Node coordinates in meters, `x` to the right and `y` up from the outer bottom-left
    /// corner. Every node belongs to at least one cell.
    pub nodes: Vec<[f64; 2]>,
    /// The three nodes of every triangle, counter-clockwise.
    pub cells: Vec<[u32; 3]>,
    /// The region of every cell, indexed like [`cells`](Self::cells).
    pub regions: Vec<Region>,
}

impl Cup {
    /// Meshes the cup with the dimensions of this module.
    #[must_use]
    pub fn new() -> Self {
        let grid = rectangle(CELLS_WIDE, CELLS_HIGH, GRID_WIDTH, HEIGHT);
        let mut cells = Vec::new();
        let mut regions = Vec::new();

        // The grid splits every square into two triangles, stored one after the other. Both
        // halves of a square go to the same region, decided at the square's centre: deciding
        // per triangle would leave single triangles sticking out of the handle's stepped edge.
        for square in grid.cells.as_chunks::<2>().0 {
            let [a, b] = square.map(|cell| centroid(&grid.nodes, &cell));

            if let Some(region) = classify([f64::midpoint(a[0], b[0]), f64::midpoint(a[1], b[1])]) {
                cells.extend_from_slice(square);
                regions.extend([region; 2]);
            }
        }

        let nodes = compact(&grid.nodes, &mut cells);

        Self {
            nodes,
            cells,
            regions,
        }
    }

    /// Borrows the mesh as the view the `femto` kernels work with.
    ///
    /// # Errors
    ///
    /// Never fails for a mesh built by [`Cup::new`]; the error is that of
    /// [`MeshView::new`] for a cell referring to a missing node.
    pub fn view(&self) -> Result<MeshView<'_, f64, u32, 2, 3>, Error> {
        MeshView::new(&self.nodes, &self.cells)
    }
}

impl Default for Cup {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the centroid of `cell` in meters.
fn centroid(nodes: &[[f64; 2]], cell: &[u32; 3]) -> [f64; 2] {
    let [a, b, c] = cell.map(|node| nodes[node as usize]);

    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0]
}

/// Returns the region a cell with centroid `[x, y]` belongs to, or `None` for air.
fn classify([x, y]: [f64; 2]) -> Option<Region> {
    if x > WIDTH {
        let radius = (x - HANDLE_CENTRE[0]).hypot(y - HANDLE_CENTRE[1]);

        return (HANDLE_INNER..=HANDLE_OUTER)
            .contains(&radius)
            .then_some(Region::Wall);
    }

    let in_wall = x < WALL || x > WIDTH - WALL || y < BOTTOM;

    if in_wall {
        Some(Region::Wall)
    } else if y < FILL {
        Some(Region::Liquid)
    } else {
        None
    }
}

/// Drops the nodes no cell uses, renumbers `cells` to match, and returns the kept nodes in
/// their original order.
fn compact(nodes: &[[f64; 2]], cells: &mut [[u32; 3]]) -> Vec<[f64; 2]> {
    let mut renumbered = vec![None; nodes.len()];
    let mut kept = Vec::new();

    for node in cells.iter_mut().flatten() {
        let index = *renumbered[*node as usize].get_or_insert_with(|| {
            kept.push(nodes[*node as usize]);
            u32::try_from(kept.len() - 1).expect("the grid has far fewer than 2^32 nodes")
        });
        *node = index;
    }

    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every node is used by a cell, and both regions are present.
    #[test]
    fn every_node_is_used_and_both_regions_exist() {
        let cup = Cup::new();
        let mut used = vec![false; cup.nodes.len()];

        for &node in cup.cells.iter().flatten() {
            used[node as usize] = true;
        }

        assert!(used.iter().all(|&flag| flag));
        assert!(cup.regions.contains(&Region::Wall));
        assert!(cup.regions.contains(&Region::Liquid));
    }

    /// The meshed area is the cup's outline minus the air above the liquid, plus the half
    /// ring of the handle, which the stepped grid matches to a few percent.
    #[test]
    fn area_matches_the_outline() {
        let cup = Cup::new();
        let body = WIDTH * HEIGHT - (WIDTH - 2.0 * WALL) * (HEIGHT - FILL);
        let handle = core::f64::consts::FRAC_PI_2 * (HANDLE_OUTER.powi(2) - HANDLE_INNER.powi(2));
        let area = cup.view().unwrap().measure().unwrap();

        assert!(((area - body) / handle - 1.0).abs() < 0.05, "{area}");
    }
}
