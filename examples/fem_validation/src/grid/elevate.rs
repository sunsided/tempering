//! Quadratic meshes made from linear ones by adding a node at the midpoint of every edge.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::{Mesh, node_id};

/// The edges of a two-node line, by local corner, in the node order of `Line3`.
const LINE_EDGES: [[usize; 2]; 1] = [[0, 1]];

/// The edges of a triangle in the node order of `Tri6`.
const TRIANGLE_EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

/// The edges of a quadrilateral in the node order of `Quad8`.
const QUADRILATERAL_EDGES: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

/// The edges of a tetrahedron in the node order of `Tet10`.
const TETRAHEDRON_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

/// Turns two-node lines into three-node lines.
#[must_use]
pub fn quadratic_lines(mesh: &Mesh<1, 2>) -> Mesh<1, 3> {
    elevate(mesh, &LINE_EDGES)
}

/// Turns three-node triangles into six-node triangles.
#[must_use]
pub fn quadratic_triangles(mesh: &Mesh<2, 3>) -> Mesh<2, 6> {
    elevate(mesh, &TRIANGLE_EDGES)
}

/// Turns four-node quadrilaterals into eight-node serendipity quadrilaterals.
#[must_use]
pub fn serendipity_quadrilaterals(mesh: &Mesh<2, 4>) -> Mesh<2, 8> {
    elevate(mesh, &QUADRILATERAL_EDGES)
}

/// Turns four-node tetrahedra into ten-node tetrahedra.
#[must_use]
pub fn quadratic_tetrahedra(mesh: &Mesh<3, 4>) -> Mesh<3, 10> {
    elevate(mesh, &TETRAHEDRON_EDGES)
}

/// Appends one node per distinct edge, at its midpoint, and lists it after the corners of
/// every cell in the order of `edges`.
///
/// Neighbouring cells share their edge nodes, so the result is conforming. `N` must be
/// `C + edges.len()`.
///
/// # Panics
///
/// Panics if `N` does not match, or the mesh outgrows 32-bit node indices.
fn elevate<const D: usize, const C: usize, const N: usize>(
    mesh: &Mesh<D, C>,
    edges: &[[usize; 2]],
) -> Mesh<D, N> {
    assert_eq!(
        N,
        C + edges.len(),
        "a quadratic cell has one node per edge more"
    );

    let mut nodes: Vec<[f64; D]> = mesh.nodes.clone();
    let mut midpoints: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut cells = Vec::with_capacity(mesh.cells.len());

    for corners in &mesh.cells {
        let mut cell = [0_u32; N];
        cell[..C].copy_from_slice(corners);

        for (slot, &[a, b]) in cell[C..].iter_mut().zip(edges) {
            let key = (corners[a].min(corners[b]), corners[a].max(corners[b]));
            *slot = *midpoints.entry(key).or_insert_with(|| {
                let (p, q) = (nodes[index(key.0)], nodes[index(key.1)]);
                nodes.push(core::array::from_fn(|axis| f64::midpoint(p[axis], q[axis])));
                node_id(nodes.len() - 1)
            });
        }

        cells.push(cell);
    }

    Mesh { nodes, cells }
}

/// Widens a node index for slice access.
fn index(node: u32) -> usize {
    usize::try_from(node).expect("node indices fit in usize")
}
