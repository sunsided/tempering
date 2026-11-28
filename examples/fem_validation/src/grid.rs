//! Structured meshes of boxes.
//!
//! These generators exist to feed the validation problems. They are not a mesher: they
//! produce regular grids of rectangles and cuboids, split into simplices or kept as
//! quadrilaterals and hexahedra, and the quadratic versions of those, and nothing else.

mod elevate;
mod structured;

pub use elevate::{
    quadratic_lines, quadratic_tetrahedra, quadratic_triangles, serendipity_quadrilaterals,
};
pub use structured::{hexahedra, interval, quadrilaterals};

use alloc::vec::Vec;

use femto_core::mesh::MeshView;

/// A mesh with owned storage: `D`-dimensional nodes and cells of `N` nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh<const D: usize, const N: usize> {
    /// Node coordinates.
    pub nodes: Vec<[f64; D]>,
    /// Node indices of each cell.
    pub cells: Vec<[u32; N]>,
}

impl<const D: usize, const N: usize> Mesh<D, N> {
    /// Borrows the mesh as the view the finite element crates work with.
    ///
    /// # Panics
    ///
    /// Panics if a cell refers to a node that does not exist, which the generators of this
    /// module never produce.
    #[must_use]
    pub fn view(&self) -> MeshView<'_, f64, u32, D, N> {
        MeshView::new(&self.nodes, &self.cells).expect("generated connectivity is in range")
    }

    /// Returns one flag per node: `true` where `predicate` holds for the node's position.
    #[must_use]
    pub fn node_flags(&self, predicate: impl Fn(&[f64; D]) -> bool) -> Vec<bool> {
        self.nodes.iter().map(predicate).collect()
    }

    /// Moves every node for which `movable` holds by a deterministic pseudo-random offset
    /// of at most `amplitude` per coordinate.
    ///
    /// Used to turn a regular grid into an irregular one for patch tests. Keep `amplitude`
    /// below a third of the grid spacing so that no cell inverts.
    pub fn distort(&mut self, amplitude: f64, movable: impl Fn(&[f64; D]) -> bool) {
        for (index, node) in self.nodes.iter_mut().enumerate() {
            if !movable(node) {
                continue;
            }

            for (axis, coordinate) in node.iter_mut().enumerate() {
                *coordinate += amplitude * unit_noise(index * D + axis);
            }
        }
    }
}

/// Returns a reproducible number in `[-1, 1]` for an integer seed.
fn unit_noise(seed: usize) -> f64 {
    let angle = 12.9898 * count(seed + 1);

    libm::sin(angle * angle)
}

/// Converts a small count to a floating-point number.
///
/// # Panics
///
/// Panics if `value` exceeds `u32::MAX`, far beyond any mesh this crate builds.
#[must_use]
pub fn count(value: usize) -> f64 {
    f64::from(u32::try_from(value).expect("mesh sizes fit in 32 bits"))
}

/// Converts a node number to the index type of the generated meshes.
fn node_id(value: usize) -> u32 {
    u32::try_from(value).expect("mesh sizes fit in 32 bits")
}

/// A triangulated rectangle `[0, width] x [0, height]` with `nx` by `ny` grid squares, each
/// split into two counter-clockwise triangles.
///
/// The diagonals alternate in a checkerboard ("union jack") pattern, which avoids the
/// directional bias of a mesh whose diagonals all point the same way.
///
/// Node `(i, j)`, column `i` and row `j`, has the index `j * (nx + 1) + i`.
#[must_use]
pub fn rectangle(nx: usize, ny: usize, width: f64, height: f64) -> Mesh<2, 3> {
    let columns = nx + 1;
    let nodes = (0..columns * (ny + 1))
        .map(|k| {
            [
                width * count(k % columns) / count(nx),
                height * count(k / columns) / count(ny),
            ]
        })
        .collect();
    let id = |i: usize, j: usize| node_id(j * columns + i);
    let cells = (0..nx * ny)
        .flat_map(|k| {
            let (i, j) = (k % nx, k / nx);
            let corners = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];

            split_square(corners, (i + j) % 2 == 0)
        })
        .collect();

    Mesh { nodes, cells }
}

/// Splits a counter-clockwise square into two counter-clockwise triangles, along the
/// diagonal from its first corner if `main_diagonal`, otherwise along the other one.
fn split_square(corners: [u32; 4], main_diagonal: bool) -> [[u32; 3]; 2] {
    let [a, b, c, d] = corners;

    if main_diagonal {
        [[a, b, c], [a, c, d]]
    } else {
        [[a, b, d], [b, c, d]]
    }
}

/// Returns the boundary edges on the side `x = width` of a mesh made by [`rectangle`],
/// ordered so that the domain lies to their left.
#[must_use]
pub fn right_edges(nx: usize, ny: usize) -> Vec<[u32; 2]> {
    let columns = nx + 1;

    (0..ny)
        .map(|j| [node_id(j * columns + nx), node_id((j + 1) * columns + nx)])
        .collect()
}

/// A tetrahedral mesh of the unit cube with `n` grid cubes per side, each split into six
/// positively oriented tetrahedra around its main diagonal (the Kuhn subdivision).
#[must_use]
pub fn unit_cube(n: usize) -> Mesh<3, 4> {
    let side = n + 1;
    let nodes = (0..side * side * side)
        .map(|k| {
            [k % side, k / side % side, k / (side * side)].map(|index| count(index) / count(n))
        })
        .collect();
    let id = |corner: [usize; 3]| node_id((corner[2] * side + corner[1]) * side + corner[0]);
    let cells = (0..n * n * n)
        .flat_map(|k| kuhn_tetrahedra([k % n, k / n % n, k / (n * n)]).map(|cell| cell.map(id)))
        .collect();

    Mesh { nodes, cells }
}

/// Returns the grid corners of the six tetrahedra of the grid cube whose lowest corner is
/// `origin`.
///
/// Each tetrahedron walks from the lowest to the highest corner of the cube along one of
/// the six orderings of the axes. Odd orderings have their last two vertices swapped so
/// that every tetrahedron is positively oriented.
fn kuhn_tetrahedra(origin: [usize; 3]) -> [[[usize; 3]; 4]; 6] {
    /// The six orderings of the axes, with `true` for the even ones.
    const ORDERS: [([usize; 3], bool); 6] = [
        ([0, 1, 2], true),
        ([1, 2, 0], true),
        ([2, 0, 1], true),
        ([0, 2, 1], false),
        ([1, 0, 2], false),
        ([2, 1, 0], false),
    ];

    ORDERS.map(|(order, even)| {
        let mut corner = origin;
        let mut cell = [origin; 4];

        for (slot, axis) in order.into_iter().enumerate() {
            corner[axis] += 1;
            cell[slot + 1] = corner;
        }

        if !even {
            cell.swap(2, 3);
        }

        cell
    })
}
