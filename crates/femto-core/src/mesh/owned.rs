//! Owned meshes, and versions of the mesh routines that allocate their own storage.
//!
//! Each function sizes its buffers from the input, calls the allocation-free routine of
//! the same name and trims the result. Use the routines in the parent module where
//! allocation is not available or the buffers should be reused.

use alloc::vec;
use alloc::vec::Vec;

use crate::mesh::boundary::{self, BoundaryFacet, FacetRecord};
use crate::mesh::subdivide::{Sizes, Storage};
use crate::mesh::topology::{HEX8_EDGES, HEX8_FACES, QUAD4_EDGES, TET4_EDGES, TRI3_EDGES};
use crate::mesh::{MeshView, adjacency, elevate, refine};
use crate::{Error, Index, Scalar};

/// Node coordinates and cell connectivity in vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh<S, I, const D: usize, const N: usize> {
    /// Coordinates of every node.
    pub nodes: Vec<[S; D]>,
    /// Node indices of every cell.
    pub cells: Vec<[I; N]>,
}

impl<S: Scalar, I: Index, const D: usize, const N: usize> Mesh<S, I, D, N> {
    /// Borrows the mesh as a [`MeshView`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] if a cell refers to a node that does not exist.
    pub fn view(&self) -> Result<MeshView<'_, S, I, D, N>, Error> {
        MeshView::new(&self.nodes, &self.cells)
    }
}

/// The cells around every node: those of node `n` are
/// `incident[offsets[n]..offsets[n + 1]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeCells {
    /// Start of every node's range in `incident`, plus the total at the end.
    pub offsets: Vec<usize>,
    /// Cell indices, ascending within each node's range.
    pub incident: Vec<usize>,
}

/// What a subdivision adds per cell, which bounds the size of its output.
struct PerCell {
    /// Edges that receive a node.
    edges: usize,
    /// Faces that receive a node.
    faces: usize,
    /// New nodes that are never shared, at cell centers.
    centers: usize,
    /// Cells produced.
    children: usize,
}

/// The allocation-free routines this module wraps all share this signature.
type Subdivision<S, I, const D: usize, const N: usize, const M: usize> =
    fn(&MeshView<'_, S, I, D, N>, Storage<'_, S, I, D, M>) -> Result<Sizes, Error>;

/// Allocates storage for the worst case of `per_cell`, runs `subdivision` and trims the
/// result to its real size.
fn subdivided<S: Scalar, I: Index, const D: usize, const N: usize, const M: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    per_cell: &PerCell,
    subdivision: Subdivision<S, I, D, N, M>,
) -> Result<Mesh<S, I, D, M>, Error> {
    let cells = mesh.cell_count();
    let mut edges = vec![[I::default(); 2]; cells * per_cell.edges];
    let mut faces = vec![[I::default(); 4]; cells * per_cell.faces];
    let node_bound = mesh.node_count() + edges.len() + faces.len() + cells * per_cell.centers;
    let mut nodes = vec![[S::ZERO; D]; node_bound];
    let mut new_cells = vec![[I::default(); M]; cells * per_cell.children];

    let sizes = subdivision(
        mesh,
        Storage {
            nodes: &mut nodes,
            cells: &mut new_cells,
            edges: &mut edges,
            faces: &mut faces,
        },
    )?;
    nodes.truncate(sizes.nodes);
    new_cells.truncate(sizes.cells);

    Ok(Mesh {
        nodes,
        cells: new_cells,
    })
}

/// [`refine::triangles`] into new vectors.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if the new node count does not fit `I`.
///
/// # Examples
///
/// ```
/// use femto_core::mesh::MeshView;
/// use femto_core::mesh::owned;
///
/// let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]];
/// let cells = [[0_u32, 1, 2]];
/// let fine = owned::refine_triangles(&MeshView::new(&nodes, &cells)?)?;
/// let finer = owned::refine_triangles(&fine.view()?)?;
///
/// assert_eq!((finer.nodes.len(), finer.cells.len()), (15, 16));
/// # Ok::<(), femto_core::Error>(())
/// ```
pub fn refine_triangles<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 3>,
) -> Result<Mesh<S, I, 2, 3>, Error> {
    let per_cell = PerCell {
        edges: TRI3_EDGES.len(),
        faces: 0,
        centers: 0,
        children: 4,
    };

    subdivided(mesh, &per_cell, refine::triangles)
}

/// [`refine::quadrilaterals`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn refine_quadrilaterals<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 4>,
) -> Result<Mesh<S, I, 2, 4>, Error> {
    let per_cell = PerCell {
        edges: QUAD4_EDGES.len(),
        faces: 0,
        centers: 1,
        children: 4,
    };

    subdivided(mesh, &per_cell, refine::quadrilaterals)
}

/// [`refine::tetrahedra`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn refine_tetrahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 4>,
) -> Result<Mesh<S, I, 3, 4>, Error> {
    let per_cell = PerCell {
        edges: TET4_EDGES.len(),
        faces: 0,
        centers: 0,
        children: 8,
    };

    subdivided(mesh, &per_cell, refine::tetrahedra)
}

/// [`refine::hexahedra`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn refine_hexahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 8>,
) -> Result<Mesh<S, I, 3, 8>, Error> {
    let per_cell = PerCell {
        edges: HEX8_EDGES.len(),
        faces: HEX8_FACES.len(),
        centers: 1,
        children: 8,
    };

    subdivided(mesh, &per_cell, refine::hexahedra)
}

/// [`elevate::triangles`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn elevate_triangles<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 3>,
) -> Result<Mesh<S, I, 2, 6>, Error> {
    let per_cell = PerCell {
        edges: TRI3_EDGES.len(),
        faces: 0,
        centers: 0,
        children: 1,
    };

    subdivided(mesh, &per_cell, elevate::triangles)
}

/// [`elevate::quadrilaterals`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn elevate_quadrilaterals<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 2, 4>,
) -> Result<Mesh<S, I, 2, 8>, Error> {
    let per_cell = PerCell {
        edges: QUAD4_EDGES.len(),
        faces: 0,
        centers: 0,
        children: 1,
    };

    subdivided(mesh, &per_cell, elevate::quadrilaterals)
}

/// [`elevate::tetrahedra`] into new vectors.
///
/// # Errors
///
/// As for [`refine_triangles`].
pub fn elevate_tetrahedra<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 4>,
) -> Result<Mesh<S, I, 3, 10>, Error> {
    let per_cell = PerCell {
        edges: TET4_EDGES.len(),
        faces: 0,
        centers: 0,
        children: 1,
    };

    subdivided(mesh, &per_cell, elevate::tetrahedra)
}

/// [`boundary::facets`] into a new vector.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if a facet belongs to more than two cells.
pub fn boundary_facets<I: Index, const N: usize, const M: usize>(
    cells: &[[I; N]],
    table: &[[usize; M]],
) -> Result<Vec<BoundaryFacet<I, M>>, Error> {
    let total = cells.len() * table.len();
    let mut records = vec![FacetRecord::default(); total];
    let mut output = vec![BoundaryFacet::default(); total];

    let count = boundary::facets(cells, table, &mut records, &mut output)?;
    output.truncate(count);

    Ok(output)
}

/// [`adjacency::node_cells`] into new vectors.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if a cell refers to a node not below
/// `node_count`.
pub fn node_cells<I: Index, const N: usize>(
    cells: &[[I; N]],
    node_count: usize,
) -> Result<NodeCells, Error> {
    let mut offsets = vec![0; node_count + 1];
    let mut incident = vec![0; cells.len() * N];

    adjacency::node_cells(cells, node_count, &mut offsets, &mut incident)?;

    Ok(NodeCells { offsets, incident })
}

#[cfg(test)]
mod tests {
    use super::{boundary_facets, elevate_tetrahedra, node_cells, refine_hexahedra};
    use crate::mesh::MeshView;
    use crate::mesh::topology::{HEX8_FACES, TET4_FACES};

    /// The corners of the unit cube in hexahedron order.
    const CUBE: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];

    /// Refining a hexahedron twice gives the 5 x 5 x 5 lattice, with 96 boundary faces.
    #[test]
    fn hexahedra_refine_twice() {
        let cells = [[0_u32, 1, 2, 3, 4, 5, 6, 7]];
        let once = refine_hexahedra(&MeshView::new(&CUBE, &cells).unwrap()).unwrap();
        let twice = refine_hexahedra(&once.view().unwrap()).unwrap();

        assert_eq!((twice.nodes.len(), twice.cells.len()), (125, 64));
        assert_eq!(
            boundary_facets(&twice.cells, &HEX8_FACES).unwrap().len(),
            96
        );
    }

    /// The elevated tetrahedron and the adjacency of its nodes have the expected sizes.
    #[test]
    fn elevation_and_adjacency_size_their_output() {
        let cells = [[0_u16, 1, 3, 4]];
        let quadratic = elevate_tetrahedra(&MeshView::new(&CUBE, &cells).unwrap()).unwrap();
        let adjacency = node_cells(&quadratic.cells, quadratic.nodes.len()).unwrap();

        assert_eq!(quadratic.nodes.len(), 14);
        assert_eq!(adjacency.offsets[14], 10);
        assert_eq!(adjacency.offsets[2] - adjacency.offsets[1], 1);
        assert_eq!(adjacency.offsets[3] - adjacency.offsets[2], 0);
        assert_eq!(boundary_facets(&cells, &TET4_FACES).unwrap().len(), 4);
    }
}
