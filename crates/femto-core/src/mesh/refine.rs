//! Uniform refinement: every cell split into `2^D` similar children.
//!
//! | Function | Cell | Children | New nodes |
//! |---|---|---|---|
//! | [`triangles`] | [`Tri3`](crate::element::Tri3) | 4 | edge midpoints |
//! | [`quadrilaterals`] | [`Quad4`](crate::element::Quad4) | 4 | edge midpoints, cell centers |
//! | [`tetrahedra`] | [`Tet4`](crate::element::Tet4) | 8 | edge midpoints |
//! | [`hexahedra`] | [`Hex8`](crate::element::Hex8) | 8 | edge midpoints, face and cell centers |
//!
//! Children keep the orientation of their parent, and shared edges and faces get one new
//! node, so a conforming mesh stays conforming. Tetrahedra are split by Bey's rule: four
//! corner tetrahedra and an inner octahedron cut along the diagonal between the midpoints
//! of edges `0-2` and `1-3`, which keeps at most three similarity classes however often
//! the mesh is refined. The node numbering of the result is described on [`Storage`].
//!
//! Every function needs [`Storage::edges`] with one entry per cell edge (`3`, `4`, `6` or
//! `12` per cell), [`Storage::cells`] with one entry per child, and [`Storage::nodes`]
//! with room for the old nodes plus the new ones; [`hexahedra`] also needs
//! [`Storage::faces`] with six entries per cell.

use crate::mesh::MeshView;
use crate::mesh::subdivide::{Scheme, Sizes, Storage, subdivide};
use crate::mesh::topology::{HEX8_EDGES, HEX8_FACES, QUAD4_EDGES, TET4_EDGES, TRI3_EDGES};
use crate::{Error, Index, Scalar};

/// Four triangles at the corners and one in the middle, in local entities: corners `0..3`,
/// then the midpoints of [`TRI3_EDGES`].
const TRIANGLE: Scheme<3, 3> = Scheme {
    edges: &TRI3_EDGES,
    faces: &[],
    center: false,
    children: &[[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]],
};

/// Four quadrilaterals around the center `8`, after the corners `0..4` and the midpoints
/// `4..8` of [`QUAD4_EDGES`].
const QUADRILATERAL: Scheme<4, 4> = Scheme {
    edges: &QUAD4_EDGES,
    faces: &[],
    center: true,
    children: &[[0, 4, 8, 7], [4, 1, 5, 8], [8, 5, 2, 6], [7, 8, 6, 3]],
};

/// Bey's eight tetrahedra, after the corners `0..4` and the midpoints `4..10` of
/// [`TET4_EDGES`] (`4 = 01`, `5 = 12`, `6 = 02`, `7 = 03`, `8 = 13`, `9 = 23`). The last
/// four fill the octahedron and share its diagonal `6-8`.
const TETRAHEDRON: Scheme<4, 4> = Scheme {
    edges: &TET4_EDGES,
    faces: &[],
    center: false,
    children: &[
        [0, 4, 6, 7],
        [4, 1, 5, 8],
        [6, 5, 2, 9],
        [7, 8, 9, 3],
        [4, 6, 7, 8],
        [4, 6, 8, 5],
        [6, 7, 8, 9],
        [6, 5, 9, 8],
    ],
};

/// The eight octants of a hexahedron, after the corners `0..8`, the midpoints `8..20` of
/// [`HEX8_EDGES`], the centers `20..26` of [`HEX8_FACES`] and the center `26`. Children
/// are ordered by their position along `x`, then `y`, then `z`.
const HEXAHEDRON: Scheme<8, 8> = Scheme {
    edges: &HEX8_EDGES,
    faces: &HEX8_FACES,
    center: true,
    children: &[
        [0, 8, 20, 11, 16, 22, 26, 25],
        [8, 1, 9, 20, 22, 17, 23, 26],
        [11, 20, 10, 3, 25, 26, 24, 19],
        [20, 9, 2, 10, 26, 23, 18, 24],
        [16, 22, 26, 25, 4, 12, 21, 15],
        [22, 17, 23, 26, 12, 5, 13, 21],
        [25, 26, 24, 19, 15, 21, 14, 7],
        [26, 23, 18, 24, 21, 13, 6, 14],
    ],
};

/// Splits every triangle into four.
///
/// # Errors
///
/// - [`temper_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if a buffer of
///   `storage` is too short.
/// - [`Error::InvalidStructure`] if the new node count does not fit `I`.
///
/// # Examples
///
/// ```
/// use femto_core::mesh::{MeshView, Storage, refine};
///
/// let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]];
/// let cells = [[0_u32, 1, 2]];
/// let mesh = MeshView::new(&nodes, &cells)?;
///
/// let mut fine_nodes = [[0.0; 2]; 6];
/// let mut fine_cells = [[0; 3]; 4];
/// let mut edges = [[0; 2]; 3];
/// let sizes = refine::triangles(
///     &mesh,
///     Storage { nodes: &mut fine_nodes, cells: &mut fine_cells, edges: &mut edges, faces: &mut [] },
/// )?;
///
/// assert_eq!((sizes.nodes, sizes.cells), (6, 4));
/// assert_eq!(fine_nodes[3], [0.5, 0.0]);
/// # Ok::<(), femto_core::Error>(())
/// ```
pub fn triangles<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 3>,
    storage: Storage<'_, S, I, 2, 3>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &TRIANGLE, storage)
}

/// Splits every quadrilateral into four through its edge midpoints and its center.
///
/// # Errors
///
/// As for [`triangles`].
pub fn quadrilaterals<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 4>,
    storage: Storage<'_, S, I, 2, 4>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &QUADRILATERAL, storage)
}

/// Splits every tetrahedron into eight by Bey's rule.
///
/// # Errors
///
/// As for [`triangles`].
pub fn tetrahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 4>,
    storage: Storage<'_, S, I, 3, 4>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &TETRAHEDRON, storage)
}

/// Splits every hexahedron into its eight octants.
///
/// # Errors
///
/// As for [`triangles`].
pub fn hexahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 8>,
    storage: Storage<'_, S, I, 3, 8>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &HEXAHEDRON, storage)
}

#[cfg(test)]
mod tests;
