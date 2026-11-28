//! Quadratic elevation: linear cells turned into their quadratic counterparts by adding a
//! node at the middle of every edge.
//!
//! | Function | From | To |
//! |---|---|---|
//! | [`triangles`] | [`Tri3`](crate::element::Tri3) | [`Tri6`](crate::element::Tri6) |
//! | [`quadrilaterals`] | [`Quad4`](crate::element::Quad4) | [`Quad8`](crate::element::Quad8) |
//! | [`tetrahedra`] | [`Tet4`](crate::element::Tet4) | [`Tet10`](crate::element::Tet10) |
//!
//! The cells keep their number and their corners; shared edges get one midside node. The
//! node numbering is described on [`Storage`]. [`Storage::edges`] needs one entry per
//! cell edge, and [`Storage::faces`] may be empty.

use crate::mesh::MeshView;
use crate::mesh::subdivide::{Scheme, Sizes, Storage, subdivide};
use crate::mesh::topology::{QUAD4_EDGES, TET4_EDGES, TRI3_EDGES};
use crate::{Error, Index, Scalar};

/// A six-node triangle: corners, then the midpoints of [`TRI3_EDGES`].
const TRIANGLE: Scheme<3, 6> = Scheme {
    edges: &TRI3_EDGES,
    faces: &[],
    center: false,
    children: &[[0, 1, 2, 3, 4, 5]],
};

/// An eight-node serendipity quadrilateral: corners, then the midpoints of
/// [`QUAD4_EDGES`].
const QUADRILATERAL: Scheme<4, 8> = Scheme {
    edges: &QUAD4_EDGES,
    faces: &[],
    center: false,
    children: &[[0, 1, 2, 3, 4, 5, 6, 7]],
};

/// A ten-node tetrahedron: corners, then the midpoints of [`TET4_EDGES`].
const TETRAHEDRON: Scheme<4, 10> = Scheme {
    edges: &TET4_EDGES,
    faces: &[],
    center: false,
    children: &[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
};

/// Turns three-node triangles into six-node ones.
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
/// use femto_core::mesh::{MeshView, Storage, elevate};
///
/// let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
/// let cells = [[0_u32, 1, 2], [0, 2, 3]];
/// let mesh = MeshView::new(&nodes, &cells)?;
///
/// let mut quadratic_nodes = [[0.0; 2]; 9];
/// let mut quadratic_cells = [[0; 6]; 2];
/// let mut edges = [[0; 2]; 6];
/// let sizes = elevate::triangles(
///     &mesh,
///     Storage {
///         nodes: &mut quadratic_nodes,
///         cells: &mut quadratic_cells,
///         edges: &mut edges,
///         faces: &mut [],
///     },
/// )?;
///
/// // The diagonal 0-2 is shared, so the two triangles add five nodes, not six.
/// assert_eq!(sizes.nodes, 9);
/// assert_eq!(quadratic_cells[0][5], quadratic_cells[1][3]);
/// # Ok::<(), femto_core::Error>(())
/// ```
pub fn triangles<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 3>,
    storage: Storage<'_, S, I, 2, 6>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &TRIANGLE, storage)
}

/// Turns four-node quadrilaterals into eight-node serendipity ones.
///
/// # Errors
///
/// As for [`triangles`].
pub fn quadrilaterals<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 4>,
    storage: Storage<'_, S, I, 2, 8>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &QUADRILATERAL, storage)
}

/// Turns four-node tetrahedra into ten-node ones.
///
/// # Errors
///
/// As for [`triangles`].
pub fn tetrahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 4>,
    storage: Storage<'_, S, I, 3, 10>,
) -> Result<Sizes, Error> {
    subdivide(mesh, &TETRAHEDRON, storage)
}
