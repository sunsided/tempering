//! Local numbering of edges and faces, and sorted tables of the distinct ones in a mesh.
//!
//! The tables list, for each cell type, the local nodes of every edge or face. Facet
//! tables are oriented: for a positively oriented cell, the facets come out with their
//! outward normal by the conventions of [`Edge2`](crate::element::Edge2),
//! [`Face3`](crate::element::Face3) and the [`Facet`](crate::element::Facet)s
//! (counter-clockwise seen from outside, outward normal to the right of an edge).

use crate::{Error, Index};

/// The edges of a triangle, oriented counter-clockwise: also its boundary facets.
pub const TRI3_EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

/// The edges of a quadrilateral, oriented counter-clockwise: also its boundary facets.
pub const QUAD4_EDGES: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

/// The boundary facets of a six-node triangle as [`Edge3`](crate::element::Edge3)s: ends,
/// then midpoint.
pub const TRI6_EDGES: [[usize; 3]; 3] = [[0, 1, 3], [1, 2, 4], [2, 0, 5]];

/// The boundary facets of an eight-node quadrilateral as
/// [`Edge3`](crate::element::Edge3)s.
pub const QUAD8_EDGES: [[usize; 3]; 4] = [[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]];

/// The six edges of a tetrahedron, in the order of the midside nodes of a
/// [`Tet10`](crate::element::Tet10).
pub const TET4_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

/// The faces of a tetrahedron, oriented outward.
pub const TET4_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

/// The faces of a ten-node tetrahedron as [`Face6`](crate::element::Face6)s, oriented
/// outward: corners, then the midpoints of their edges in [`Tri6`](crate::element::Tri6)
/// order.
pub const TET10_FACES: [[usize; 6]; 4] = [
    [1, 2, 3, 5, 9, 8],
    [0, 3, 2, 7, 9, 6],
    [0, 1, 3, 4, 8, 7],
    [0, 2, 1, 6, 5, 4],
];

/// The twelve edges of a hexahedron: the bottom square, the top square, the four
/// verticals.
pub const HEX8_EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// The faces of a hexahedron as [`Face4`](crate::element::Face4)s, oriented outward:
/// bottom, top, then the sides `y = -1`, `x = 1`, `y = 1`, `x = -1`.
pub const HEX8_FACES: [[usize; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
];

/// Returns the global nodes of local entity `local` of `cell`, sorted ascending: the key
/// that identifies an edge or face regardless of the cell it is seen from.
#[must_use]
pub fn sorted_key<I: Index, const N: usize, const M: usize>(
    cell: &[I; N],
    local: &[usize; M],
) -> [I; M] {
    let mut key = local.map(|node| cell[node]);
    key.sort_unstable();

    key
}

/// Writes the distinct edges or faces of `cells` under `table` into `keys`, sorted, each
/// as its [`sorted_key`], and returns how many there are.
///
/// `keys` needs room for one entry per cell and table row; the distinct ones occupy the
/// front afterwards. Their position in that prefix is a stable numbering of the edges or
/// faces, which [`position`] looks up.
///
/// # Errors
///
/// Returns [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if `keys`
/// holds fewer than `cells.len() * table.len()` entries.
pub fn unique_keys<I: Index, const N: usize, const M: usize>(
    cells: &[[I; N]],
    table: &[[usize; M]],
    keys: &mut [[I; M]],
) -> Result<usize, Error> {
    let total = cells.len() * table.len();
    tempering_core::ensure_capacity(total, keys.len())?;

    for (slot, (cell, local)) in keys.iter_mut().zip(
        cells
            .iter()
            .flat_map(|cell| table.iter().map(move |local| (cell, local))),
    ) {
        *slot = sorted_key(cell, local);
    }

    let keys = &mut keys[..total];
    keys.sort_unstable();

    Ok(deduplicate(keys))
}

/// Returns the position of `key` among the first `count` entries of a table made by
/// [`unique_keys`].
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if the key is not in the table.
pub fn position<I: Index, const M: usize>(keys: &[[I; M]], key: &[I; M]) -> Result<usize, Error> {
    keys.binary_search(key).map_err(|_| Error::InvalidStructure)
}

/// Moves the distinct entries of a sorted slice to its front and returns their number.
fn deduplicate<T: PartialEq + Copy>(sorted: &mut [T]) -> usize {
    let mut count = 0;

    for index in 0..sorted.len() {
        if count == 0 || sorted[index] != sorted[count - 1] {
            sorted[count] = sorted[index];
            count += 1;
        }
    }

    count
}

#[cfg(test)]
mod tests {
    use super::{TRI3_EDGES, position, unique_keys};

    /// Two triangles sharing an edge have five distinct edges.
    #[test]
    fn shared_edges_are_counted_once() {
        let cells = [[0_u32, 1, 2], [0, 2, 3]];
        let mut keys = [[0_u32; 2]; 6];

        let count = unique_keys(&cells, &TRI3_EDGES, &mut keys).unwrap();

        assert_eq!(count, 5);
        assert_eq!(&keys[..5], &[[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]);
        assert_eq!(position(&keys[..count], &[0, 2]), Ok(1));
        assert!(position(&keys[..count], &[1, 3]).is_err());
        assert!(unique_keys(&cells, &TRI3_EDGES, &mut keys[..5]).is_err());
    }
}
