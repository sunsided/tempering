//! Borrowed meshes and the allocation-free routines that work on them.
//!
//! The crate never owns a mesh. Callers keep node coordinates and connectivity wherever
//! they like, as long as they can lend them as two slices; [`MeshView`] bundles the two,
//! checks the indices once, and builds cells on demand.
//!
//! Everything else here writes into caller storage:
//!
//! - [`topology`]: local edge and face tables of every cell type, and sorted tables of the
//!   distinct edges or faces of a mesh.
//! - [`adjacency`]: the cells around every node, in compressed-row form.
//! - [`boundary`]: the facets that belong to one cell only, oriented outward.
//! - [`refine`]: uniform refinement of triangles, quadrilaterals, tetrahedra and
//!   hexahedra.
//! - [`elevate`]: linear cells turned into six-node triangles, eight-node quadrilaterals
//!   and ten-node tetrahedra.
//!
//! None of it is a mesher: the coarse mesh always comes from the caller. With the `alloc`
//! feature, [`owned`] offers the same routines returning `Vec`s.

pub mod adjacency;
pub mod boundary;
pub mod elevate;
#[cfg(feature = "alloc")]
pub mod owned;
pub mod refine;
mod subdivide;
pub mod topology;

pub use subdivide::{Sizes, Storage};

use crate::element::{AffineCell, ElementNodes, SimplexVertices};
use crate::{Error, Index, Scalar, ensure_len};

/// Node coordinates and cell connectivity, borrowed from the caller.
///
/// `D` is the space dimension and `N` the number of nodes per cell. A view over volume
/// cells has `N = D + 1`; a view over boundary cells (edges of a planar mesh, faces of a
/// tetrahedral mesh) has `N = D` and shares the node slice of the volume mesh.
///
/// # Degrees of freedom
///
/// For a field with `K` components per node, the degree of freedom of node `n` and
/// component `i` is `n * K + i`. [`gather`](Self::gather) and
/// [`scatter_add`](Self::scatter_add) follow that convention.
///
/// # Examples
///
/// ```
/// use femto_core::element::AffineCell;
/// use femto_core::mesh::MeshView;
///
/// // The unit square, split along a diagonal.
/// let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
/// let cells = [[0_u16, 1, 2], [0, 2, 3]];
/// let mesh = MeshView::new(&nodes, &cells)?;
///
/// let area: f64 = (0..mesh.cell_count())
///     .map(|index| mesh.cell(index).map(|cell| cell.measure()))
///     .sum::<Result<f64, _>>()?;
///
/// assert_eq!(area, 1.0);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, PartialEq)]
pub struct MeshView<'a, S, I, const D: usize, const N: usize> {
    /// Coordinates of every node.
    nodes: &'a [[S; D]],
    /// Node indices of every cell. Every index is smaller than `nodes.len()`.
    cells: &'a [[I; N]],
}

impl<S, I, const D: usize, const N: usize> Clone for MeshView<'_, S, I, D, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, I, const D: usize, const N: usize> Copy for MeshView<'_, S, I, D, N> {}

impl<'a, S: Scalar, I: Index, const D: usize, const N: usize> MeshView<'a, S, I, D, N> {
    /// Wraps node coordinates and connectivity after checking every node index.
    ///
    /// The check is linear in the number of cells. Cell geometry is not validated here;
    /// a degenerate cell is reported when it is built.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] if a cell refers to a node that does not exist.
    pub fn new(nodes: &'a [[S; D]], cells: &'a [[I; N]]) -> Result<Self, Error> {
        let in_range = cells
            .iter()
            .flatten()
            .all(|index| index.to_usize() < nodes.len());

        if !in_range {
            return Err(Error::InvalidStructure);
        }

        Ok(Self { nodes, cells })
    }

    /// Number of nodes.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of cells.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// The node coordinates.
    #[must_use]
    pub const fn nodes(&self) -> &'a [[S; D]] {
        self.nodes
    }

    /// The connectivity.
    #[must_use]
    pub const fn cells(&self) -> &'a [[I; N]] {
        self.cells
    }

    /// Returns the node indices of a cell as `usize`.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    #[must_use]
    pub fn cell_nodes(&self, cell: usize) -> [usize; N] {
        self.cells[cell].map(Index::to_usize)
    }

    /// Returns the vertex coordinates of a cell.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    #[must_use]
    pub fn vertices(&self, cell: usize) -> [[S; D]; N] {
        self.cell_nodes(cell).map(|node| self.nodes[node])
    }

    /// Builds the volume cell with the given index: a [`Tri3`](crate::element::Tri3) for
    /// a planar mesh, a [`Tet4`](crate::element::Tet4) for a tetrahedral one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the cell is degenerate.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    pub fn cell(
        &self,
        cell: usize,
    ) -> Result<<[[S; D]; N] as SimplexVertices<S, D, N>>::Cell, Error>
    where
        [[S; D]; N]: SimplexVertices<S, D, N>,
    {
        self.vertices(cell).into_cell()
    }

    /// Builds the element with the given index, of whatever type the node count selects:
    /// a [`Quad4`](crate::element::Quad4) for four nodes in 2D, a
    /// [`Tet10`](crate::element::Tet10) for ten in 3D, and so on (see
    /// [`ElementNodes`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the cell is degenerate.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    pub fn element(
        &self,
        cell: usize,
    ) -> Result<<[[S; D]; N] as ElementNodes<S, D, N>>::Element, Error>
    where
        [[S; D]; N]: ElementNodes<S, D, N>,
    {
        self.vertices(cell).into_element()
    }

    /// Checks every cell and returns the total measure of the mesh.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] for the first degenerate cell.
    pub fn measure(&self) -> Result<S, Error>
    where
        [[S; D]; N]: SimplexVertices<S, D, N>,
    {
        let mut total = S::ZERO;

        for cell in 0..self.cell_count() {
            total += self.cell(cell)?.measure();
        }

        Ok(total)
    }

    /// Reads the values of a cell's nodes out of a global vector with `K` components per
    /// node.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `global` does not hold
    /// `node_count * K` entries.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    pub fn gather<const K: usize>(&self, cell: usize, global: &[S]) -> Result<[[S; K]; N], Error> {
        ensure_len(self.node_count() * K, global.len())?;

        Ok(self
            .cell_nodes(cell)
            .map(|node| core::array::from_fn(|component| global[node * K + component])))
    }

    /// Adds the values of a cell's nodes into a global vector with `K` components per node.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `global` does not hold
    /// `node_count * K` entries.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not smaller than [`cell_count`](Self::cell_count).
    pub fn scatter_add<const K: usize>(
        &self,
        cell: usize,
        local: &[[S; K]; N],
        global: &mut [S],
    ) -> Result<(), Error> {
        ensure_len(self.node_count() * K, global.len())?;

        for (node, values) in self.cell_nodes(cell).into_iter().zip(local) {
            for (entry, &value) in global[node * K..(node + 1) * K].iter_mut().zip(values) {
                *entry += value;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::MeshView;
    use crate::Error;
    use crate::element::LinearSimplex;
    use crate::testing::{assert_all_close, assert_close};

    /// Nodes of the unit square.
    const NODES: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    /// Two triangles covering the unit square.
    const CELLS: [[u16; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

    /// Counts, vertices and the total area of a two-triangle square.
    #[test]
    fn view_reports_its_contents() {
        let mesh = MeshView::new(&NODES, &CELLS).unwrap();

        assert_eq!((mesh.node_count(), mesh.cell_count()), (4, 2));
        assert_eq!(mesh.cell_nodes(1), [0, 2, 3]);
        assert_all_close(&mesh.vertices(1)[1], &[1.0, 1.0], 0.0);
        assert_close(mesh.measure().unwrap(), 1.0, 1e-15);
        assert_all_close(&mesh.cell(0).unwrap().gradients()[0], &[-1.0, 0.0], 1e-15);
    }

    /// A connectivity entry past the node slice is rejected.
    #[test]
    fn out_of_range_indices_are_rejected() {
        let cells = [[0_u32, 1, 4]];

        assert_eq!(MeshView::new(&NODES, &cells), Err(Error::InvalidStructure));
    }

    /// A degenerate cell surfaces when it is built, not when the view is created.
    #[test]
    fn degenerate_cells_surface_on_use() {
        let cells = [[0_usize, 1, 1]];
        let mesh = MeshView::new(&NODES, &cells).unwrap();

        assert_eq!(mesh.cell(0), Err(Error::DegenerateElement));
        assert_eq!(mesh.measure(), Err(Error::DegenerateElement));
    }

    /// Gather and scatter use `node * K + component` and check the global length.
    #[test]
    fn gather_and_scatter_follow_the_dof_convention() {
        let mesh = MeshView::new(&NODES, &CELLS).unwrap();
        let mut global = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0];

        let local: [[f64; 2]; 3] = mesh.gather(1, &global).unwrap();
        mesh.scatter_add(1, &[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], &mut global)
            .unwrap();

        assert_all_close(
            local.as_flattened(),
            &[0.0, 1.0, 20.0, 21.0, 30.0, 31.0],
            0.0,
        );
        assert_all_close(
            &global,
            &[1.0, 3.0, 10.0, 11.0, 23.0, 25.0, 35.0, 37.0],
            0.0,
        );
        assert!(mesh.gather::<1>(0, &global).is_err());
        assert!(mesh.scatter_add(0, &[[0.0]; 3], &mut global).is_err());
    }
}
