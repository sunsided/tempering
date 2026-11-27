//! A structured tetrahedral mesh of a box.

use alloc::vec::Vec;

/// A box split into grid cubes of equal edge length, each cube into six tetrahedra.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// Node positions. Node `(i, j, k)` of the grid has the index
    /// `(k * (cubes[1] + 1) + j) * (cubes[0] + 1) + i`.
    pub nodes: Vec<[f64; 3]>,
    /// The tetrahedra, positively oriented.
    pub cells: Vec<[u32; 4]>,
    /// Number of grid cubes along each axis.
    pub cubes: [usize; 3],
}

impl Block {
    /// Builds the box `[0, cubes[0] * edge] x [0, cubes[1] * edge] x [0, cubes[2] * edge]`.
    ///
    /// Every cube is split around its main diagonal (the Kuhn subdivision), so that the
    /// faces of neighboring cubes match.
    ///
    /// # Panics
    ///
    /// Panics if the mesh has more than `u32::MAX` nodes.
    #[must_use]
    pub fn new(cubes: [usize; 3], edge: f64) -> Self {
        let sides = cubes.map(|count| count + 1);
        let id =
            |corner: [usize; 3]| index((corner[2] * sides[1] + corner[1]) * sides[0] + corner[0]);
        let nodes = (0..sides[0] * sides[1] * sides[2])
            .map(|n| {
                [
                    n % sides[0],
                    n / sides[0] % sides[1],
                    n / (sides[0] * sides[1]),
                ]
                .map(|coordinate| edge * f64::from(index(coordinate)))
            })
            .collect();
        let cells = (0..cubes[0] * cubes[1] * cubes[2])
            .flat_map(|c| {
                let origin = [
                    c % cubes[0],
                    c / cubes[0] % cubes[1],
                    c / (cubes[0] * cubes[1]),
                ];

                kuhn_tetrahedra(origin).map(|cell| cell.map(id))
            })
            .collect();

        Self {
            nodes,
            cells,
            cubes,
        }
    }

    /// Returns the grid coordinate of node `node` along the first axis.
    #[must_use]
    pub const fn column(&self, node: usize) -> usize {
        node % (self.cubes[0] + 1)
    }
}

/// Converts a node number to the index type of the mesh.
///
/// # Panics
///
/// Panics if `node` does not fit into `u32`.
fn index(node: usize) -> u32 {
    u32::try_from(node).expect("meshes of this example have far fewer than 2^32 nodes")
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

#[cfg(test)]
mod tests {
    use femto::element::AffineCell;
    use femto::mesh::MeshView;

    use super::Block;

    /// The tetrahedra are positively oriented and fill the box.
    #[test]
    fn block_fills_its_box() {
        let block = Block::new([4, 2, 3], 0.5);
        let mesh = MeshView::new(&block.nodes, &block.cells).unwrap();

        assert_eq!(block.nodes.len(), 5 * 3 * 4);
        assert_eq!(block.cells.len(), 6 * 24);
        assert!((mesh.measure().unwrap() - 3.0).abs() < 1e-12);

        for cell in 0..mesh.cell_count() {
            assert!(mesh.cell(cell).unwrap().measure() > 0.0);
        }

        assert_eq!(block.column(7), 2);
        assert!((block.nodes[7][0] - 1.0).abs() < 1e-12);
    }
}
