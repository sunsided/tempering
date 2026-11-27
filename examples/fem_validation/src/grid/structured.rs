//! Structured meshes of quadrilaterals, hexahedra and lines.

use alloc::vec::Vec;

use super::{Mesh, count, node_id};

/// A rectangle `[0, width] x [0, height]` split into `nx` by `ny` counter-clockwise
/// quadrilaterals.
///
/// Node `(i, j)`, column `i` and row `j`, has the index `j * (nx + 1) + i`, as in
/// [`rectangle`](super::rectangle).
#[must_use]
pub fn quadrilaterals(nx: usize, ny: usize, width: f64, height: f64) -> Mesh<2, 4> {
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
        .map(|k| {
            let (i, j) = (k % nx, k / nx);
            [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]
        })
        .collect();

    Mesh { nodes, cells }
}

/// The unit cube split into `n^3` positively oriented hexahedra, with the node order of
/// [`Hex8`](femto_core::element::Hex8).
#[must_use]
pub fn hexahedra(n: usize) -> Mesh<3, 8> {
    let side = n + 1;
    let nodes = (0..side * side * side)
        .map(|k| {
            [k % side, k / side % side, k / (side * side)].map(|index| count(index) / count(n))
        })
        .collect();
    let id = |x: usize, y: usize, z: usize| node_id((z * side + y) * side + x);
    let cells = (0..n * n * n)
        .map(|k| {
            let (x, y, z) = (k % n, k / n % n, k / (n * n));
            [
                id(x, y, z),
                id(x + 1, y, z),
                id(x + 1, y + 1, z),
                id(x, y + 1, z),
                id(x, y, z + 1),
                id(x + 1, y, z + 1),
                id(x + 1, y + 1, z + 1),
                id(x, y + 1, z + 1),
            ]
        })
        .collect();

    Mesh { nodes, cells }
}

/// The unit interval split into `n` two-node lines.
#[must_use]
pub fn interval(n: usize) -> Mesh<1, 2> {
    let nodes: Vec<[f64; 1]> = (0..=n).map(|k| [count(k) / count(n)]).collect();
    let cells = (0..n).map(|k| [node_id(k), node_id(k + 1)]).collect();

    Mesh { nodes, cells }
}
