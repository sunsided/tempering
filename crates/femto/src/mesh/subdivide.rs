//! The shared driver of [`refine`](super::refine) and [`elevate`](super::elevate): new
//! nodes on edges, faces and cell centers, and new cells built from them by a table.
//!
//! Every cell is described by its *local entities*: its corners `0..N`, then the
//! midpoints of the rows of [`Scheme::edges`], then the centers of the rows of
//! [`Scheme::faces`], then, if [`Scheme::center`] is set, its own center. A new cell is a
//! row of [`Scheme::children`] that lists local entities.
//!
//! Global numbering of the output: the original nodes keep their numbers, then follow
//! the distinct edges, the distinct faces and the cell centers, each block sorted the way
//! [`unique_keys`] sorts it. Every new node is the average of the corners that define it,
//! which keeps the geometry of straight-sided and multilinear cells exactly.

use crate::mesh::MeshView;
use crate::mesh::topology::{position, sorted_key, unique_keys};
use crate::{Error, Index, Scalar};

/// The most local entities a scheme uses: the 27 lattice points of a refined hexahedron.
const MAX_ENTITIES: usize = 27;

/// How a cell type is subdivided.
#[derive(Debug)]
pub(super) struct Scheme<const N: usize, const M: usize> {
    /// The local corners of every edge that receives a midpoint.
    pub edges: &'static [[usize; 2]],
    /// The local corners of every face that receives a center. Empty unless the faces are
    /// quadrilaterals of a hexahedron.
    pub faces: &'static [[usize; 4]],
    /// Whether every cell receives a node at its center.
    pub center: bool,
    /// The new cells of one old cell, as local entities.
    pub children: &'static [[usize; M]],
}

/// Caller storage for a subdivided mesh, and the scratch it is built with.
#[derive(Debug)]
pub struct Storage<'a, S, I, const D: usize, const M: usize> {
    /// Receives the nodes of the new mesh. Needs room for the old nodes plus one node per
    /// distinct edge (and face, and cell, where the operation adds them).
    pub nodes: &'a mut [[S; D]],
    /// Receives the cells of the new mesh.
    pub cells: &'a mut [[I; M]],
    /// Scratch for the edge table: one entry per cell and edge of a cell.
    pub edges: &'a mut [[I; 2]],
    /// Scratch for the face table: one entry per cell and face of a cell where faces get
    /// nodes, otherwise unused and may be empty.
    pub faces: &'a mut [[I; 4]],
}

/// The size of a subdivided mesh: the leading parts of [`Storage::nodes`] and
/// [`Storage::cells`] that hold it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sizes {
    /// Number of nodes written.
    pub nodes: usize,
    /// Number of cells written.
    pub cells: usize,
}

/// The distinct entities of a mesh that receive new nodes.
struct Entities<'k, I> {
    /// Sorted distinct edges.
    edges: &'k [[I; 2]],
    /// Sorted distinct faces.
    faces: &'k [[I; 4]],
    /// Whether cell centers are added.
    center: bool,
}

impl<I: Index> Entities<'_, I> {
    /// The global number of the first new node of each block: edges, faces, centers.
    fn offsets(&self, node_count: usize) -> [usize; 3] {
        let edges = node_count;
        let faces = edges + self.edges.len();

        [edges, faces, faces + self.faces.len()]
    }
}

/// Subdivides `mesh` by `scheme` into `storage`.
///
/// # Errors
///
/// - [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if a buffer of
///   `storage` is too short.
/// - [`Error::InvalidStructure`] if the new node count does not fit the index type.
pub(super) fn subdivide<S: Scalar, I: Index, const D: usize, const N: usize, const M: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    scheme: &Scheme<N, M>,
    storage: Storage<'_, S, I, D, M>,
) -> Result<Sizes, Error> {
    let Storage {
        nodes,
        cells,
        edges,
        faces,
    } = storage;
    let edge_count = unique_keys(mesh.cells(), scheme.edges, edges)?;
    let face_count = unique_keys(mesh.cells(), scheme.faces, faces)?;
    let entities = Entities {
        edges: &edges[..edge_count],
        faces: &faces[..face_count],
        center: scheme.center,
    };

    let sizes = sizes(mesh, scheme, &entities);
    tempering_core::ensure_capacity(sizes.nodes, nodes.len())?;
    tempering_core::ensure_capacity(sizes.cells, cells.len())?;

    if sizes.nodes > 0 {
        I::from_usize(sizes.nodes - 1).ok_or(Error::InvalidStructure)?;
    }

    write_nodes(mesh, &entities, nodes);
    write_cells(mesh, scheme, &entities, cells)?;

    Ok(sizes)
}

/// Counts the nodes and cells of the subdivided mesh.
fn sizes<S: Scalar, I: Index, const D: usize, const N: usize, const M: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    scheme: &Scheme<N, M>,
    entities: &Entities<'_, I>,
) -> Sizes {
    let centers = if entities.center {
        mesh.cell_count()
    } else {
        0
    };

    Sizes {
        nodes: entities.offsets(mesh.node_count())[2] + centers,
        cells: mesh.cell_count() * scheme.children.len(),
    }
}

/// Copies the old nodes and appends the edge midpoints, face centers and cell centers.
fn write_nodes<S: Scalar, I: Index, const D: usize, const N: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    entities: &Entities<'_, I>,
    nodes: &mut [[S; D]],
) {
    let (old, new) = nodes.split_at_mut(mesh.node_count());
    old.copy_from_slice(mesh.nodes());

    let edges = entities.edges.iter().map(|key| centroid(mesh.nodes(), key));
    let faces = entities.faces.iter().map(|key| centroid(mesh.nodes(), key));
    let centers = mesh
        .cells()
        .iter()
        .filter(|_| entities.center)
        .map(|cell| centroid(mesh.nodes(), cell));

    for (slot, point) in new.iter_mut().zip(edges.chain(faces).chain(centers)) {
        *slot = point;
    }
}

/// Writes the children of every cell.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if an edge or face is missing from the tables,
/// which cannot happen for tables built from the same cells.
fn write_cells<S: Scalar, I: Index, const D: usize, const N: usize, const M: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    scheme: &Scheme<N, M>,
    entities: &Entities<'_, I>,
    cells: &mut [[I; M]],
) -> Result<(), Error> {
    let offsets = entities.offsets(mesh.node_count());
    let mut children = cells.chunks_exact_mut(scheme.children.len().max(1));

    for (index, cell) in mesh.cells().iter().enumerate() {
        let local = local_entities(cell, index, scheme, entities, offsets)?;
        let Some(slots) = children.next() else {
            break;
        };

        for (slot, child) in slots.iter_mut().zip(scheme.children) {
            *slot = child.map(|entity| local[entity]);
        }
    }

    Ok(())
}

/// Returns the global node of every local entity of one cell.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if an edge or face is missing from the tables or a
/// node number does not fit `I`.
fn local_entities<I: Index, const N: usize, const M: usize>(
    cell: &[I; N],
    index: usize,
    scheme: &Scheme<N, M>,
    entities: &Entities<'_, I>,
    [edge_offset, face_offset, center_offset]: [usize; 3],
) -> Result<[I; MAX_ENTITIES], Error> {
    let narrow = |value: usize| I::from_usize(value).ok_or(Error::InvalidStructure);
    let mut local = [I::default(); MAX_ENTITIES];
    local[..N].copy_from_slice(cell);

    let mut next = N;

    for edge in scheme.edges {
        local[next] = narrow(edge_offset + position(entities.edges, &sorted_key(cell, edge))?)?;
        next += 1;
    }

    for face in scheme.faces {
        local[next] = narrow(face_offset + position(entities.faces, &sorted_key(cell, face))?)?;
        next += 1;
    }

    if scheme.center {
        local[next] = narrow(center_offset + index)?;
    }

    Ok(local)
}

/// Returns the average of the nodes `indices` refers to.
fn centroid<S: Scalar, I: Index, const D: usize, const K: usize>(
    nodes: &[[S; D]],
    indices: &[I; K],
) -> [S; D] {
    let weight = S::ONE / S::from_f64(f64::from(u32::try_from(K).unwrap_or(u32::MAX)));

    core::array::from_fn(|axis| {
        indices
            .iter()
            .map(|node| nodes[node.to_usize()][axis])
            .fold(S::ZERO, |sum, value| sum + value)
            * weight
    })
}
