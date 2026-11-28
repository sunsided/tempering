//! Tests of uniform refinement and quadratic elevation.

use super::{hexahedra, quadrilaterals, tetrahedra, triangles};
use crate::element::{Element, Orientation};
use crate::mesh::boundary::{BoundaryFacet, FacetRecord, facets};
use crate::mesh::topology::{HEX8_FACES, TET4_FACES, TRI3_EDGES};
use crate::mesh::{MeshView, Sizes, Storage, elevate};
use crate::testing::assert_close;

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

/// The six tetrahedra around the main diagonal of the unit cube, positively oriented.
const CUBE_TETRAHEDRA: [[u32; 4]; 6] = [
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
];

/// Asserts that every cell of `mesh` is positively oriented and that the cells add up to
/// `measure`.
#[track_caller]
fn assert_positive_cover<const D: usize, const N: usize>(
    mesh: &MeshView<'_, f64, u32, D, N>,
    measure: f64,
) where
    [[f64; D]; N]: crate::element::ElementNodes<f64, D, N>,
{
    let mut total = 0.0;

    for cell in 0..mesh.cell_count() {
        let element = mesh.element(cell).unwrap();

        assert_eq!(element.orientation(), Orientation::Positive, "cell {cell}");
        total += element.volume().unwrap();
    }

    assert_close(total, measure, 1e-12);
}

/// Counts the boundary facets of `cells` under `table`.
fn boundary_count<const N: usize, const M: usize>(
    cells: &[[u32; N]],
    table: &[[usize; M]],
) -> usize {
    let total = cells.len() * table.len();
    let mut records = vec_of(FacetRecord::default(), total);
    let mut output = vec_of(BoundaryFacet::default(), total);

    facets(cells, table, &mut records, &mut output).unwrap()
}

/// A fixed-capacity stand-in for `vec![value; len]`, as the crate has no allocator.
fn vec_of<T: Copy>(value: T, len: usize) -> heapless_slice::Buffer<T> {
    heapless_slice::Buffer::new(value, len)
}

/// A small boxed-slice replacement backed by a fixed array.
mod heapless_slice {
    use core::ops::{Deref, DerefMut};

    /// Room for the largest test mesh.
    const CAPACITY: usize = 4096;

    /// The first `len` entries of a fixed array.
    pub(super) struct Buffer<T> {
        /// The storage.
        items: [T; CAPACITY],
        /// The number of entries in use.
        len: usize,
    }

    impl<T: Copy> Buffer<T> {
        /// Fills `len` entries with `value`.
        ///
        /// # Panics
        ///
        /// Panics if `len` exceeds the capacity.
        pub(super) fn new(value: T, len: usize) -> Self {
            assert!(len <= CAPACITY, "test buffer too small");

            Self {
                items: [value; CAPACITY],
                len,
            }
        }
    }

    impl<T> Deref for Buffer<T> {
        type Target = [T];

        fn deref(&self) -> &[T] {
            &self.items[..self.len]
        }
    }

    impl<T> DerefMut for Buffer<T> {
        fn deref_mut(&mut self) -> &mut [T] {
            &mut self.items[..self.len]
        }
    }
}

/// Refining the two-triangle square twice gives 25 nodes and 32 positive triangles that
/// still cover it, with every boundary edge split in two each time.
#[test]
fn triangles_refine_conformingly() {
    let nodes = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let cells = [[0_u32, 1, 2], [0, 2, 3]];
    let mesh = MeshView::new(&nodes, &cells).unwrap();

    let mut middle_nodes = [[0.0; 2]; 9];
    let mut middle_cells = [[0; 3]; 8];
    let mut edges = [[0; 2]; 24];
    let sizes = triangles(
        &mesh,
        Storage {
            nodes: &mut middle_nodes,
            cells: &mut middle_cells,
            edges: &mut edges[..6],
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(sizes, Sizes { nodes: 9, cells: 8 });

    let middle = MeshView::new(&middle_nodes, &middle_cells).unwrap();
    let mut fine_nodes = [[0.0; 2]; 25];
    let mut fine_cells = [[0; 3]; 32];
    let sizes = triangles(
        &middle,
        Storage {
            nodes: &mut fine_nodes,
            cells: &mut fine_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(
        sizes,
        Sizes {
            nodes: 25,
            cells: 32
        }
    );
    assert_positive_cover(&MeshView::new(&fine_nodes, &fine_cells).unwrap(), 1.0);
    assert_eq!(boundary_count(&fine_cells, &TRI3_EDGES), 16);
}

/// A 2 x 1 strip of quadrilaterals becomes a 4 x 2 strip on a 5 x 3 lattice.
#[test]
fn quadrilaterals_refine_into_a_lattice() {
    let nodes = [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 1.0],
    ];
    let cells = [[0_u32, 1, 4, 3], [1, 2, 5, 4]];
    let mesh = MeshView::new(&nodes, &cells).unwrap();

    let mut fine_nodes = [[0.0; 2]; 15];
    let mut fine_cells = [[0; 4]; 8];
    let mut edges = [[0; 2]; 8];
    let sizes = quadrilaterals(
        &mesh,
        Storage {
            nodes: &mut fine_nodes,
            cells: &mut fine_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(
        sizes,
        Sizes {
            nodes: 15,
            cells: 8
        }
    );
    assert_positive_cover(&MeshView::new(&fine_nodes, &fine_cells).unwrap(), 2.0);

    for node in &fine_nodes {
        assert!(node.iter().all(|c| (c * 2.0).fract() == 0.0), "{node:?}");
    }
}

/// Bey's rule on the tetrahedral cube: 48 positive children of one eighth of their
/// parent each, and every boundary triangle split into four.
#[test]
fn tetrahedra_refine_into_positive_children() {
    let mesh = MeshView::new(&CUBE, &CUBE_TETRAHEDRA).unwrap();
    let mut fine_nodes = [[0.0; 3]; 27];
    let mut fine_cells = [[0; 4]; 48];
    let mut edges = [[0; 2]; 36];
    let sizes = tetrahedra(
        &mesh,
        Storage {
            nodes: &mut fine_nodes,
            cells: &mut fine_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(
        sizes,
        Sizes {
            nodes: 27,
            cells: 48
        }
    );

    let fine = MeshView::new(&fine_nodes, &fine_cells).unwrap();
    assert_positive_cover(&fine, 1.0);

    for cell in 0..fine.cell_count() {
        assert_close(
            fine.element(cell).unwrap().volume().unwrap(),
            1.0 / 48.0,
            1e-15,
        );
    }

    assert_eq!(boundary_count(&CUBE_TETRAHEDRA, &TET4_FACES), 12);
    assert_eq!(boundary_count(&fine_cells, &TET4_FACES), 48);
}

/// Two hexahedra side by side become a 4 x 2 x 2 block on a 5 x 3 x 3 lattice.
#[test]
fn hexahedra_refine_into_octants() {
    let mut nodes = [[0.0; 3]; 12];

    for (index, node) in nodes.iter_mut().enumerate() {
        let x = index % 3;
        let y = (index / 3) % 2;
        let z = index / 6;
        *node = [x, y, z].map(|c| f64::from(u32::try_from(c).unwrap()));
    }

    let cells = [[0_u32, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]];
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let mut fine_nodes = [[0.0; 3]; 45];
    let mut fine_cells = [[0; 8]; 16];
    let mut edges = [[0; 2]; 24];
    let mut faces = [[0; 4]; 12];
    let sizes = hexahedra(
        &mesh,
        Storage {
            nodes: &mut fine_nodes,
            cells: &mut fine_cells,
            edges: &mut edges,
            faces: &mut faces,
        },
    )
    .unwrap();

    assert_eq!(
        sizes,
        Sizes {
            nodes: 45,
            cells: 16
        }
    );
    assert_positive_cover(&MeshView::new(&fine_nodes, &fine_cells).unwrap(), 2.0);
    assert_eq!(boundary_count(&cells, &HEX8_FACES), 10);
    assert_eq!(boundary_count(&fine_cells, &HEX8_FACES), 40);
}

/// Short buffers are reported before anything is written.
#[test]
fn short_storage_is_reported() {
    let mesh = MeshView::new(&CUBE, &CUBE_TETRAHEDRA).unwrap();
    let mut fine_nodes = [[0.0; 3]; 26];
    let mut fine_cells = [[0; 4]; 48];
    let mut edges = [[0; 2]; 36];

    let result = tetrahedra(
        &mesh,
        Storage {
            nodes: &mut fine_nodes,
            cells: &mut fine_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    );

    assert!(result.is_err());
    assert_eq!(fine_nodes[0], [0.0; 3]);
}

/// Elevated tetrahedra are valid ten-node cells that keep the volume of the cube, and
/// their midside nodes sit at the edge midpoints.
#[test]
fn tetrahedra_elevate_to_ten_nodes() {
    let mesh = MeshView::new(&CUBE, &CUBE_TETRAHEDRA).unwrap();
    let mut quadratic_nodes = [[0.0; 3]; 27];
    let mut quadratic_cells = [[0; 10]; 6];
    let mut edges = [[0; 2]; 36];
    let sizes = elevate::tetrahedra(
        &mesh,
        Storage {
            nodes: &mut quadratic_nodes,
            cells: &mut quadratic_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(sizes.cells, 6);

    let quadratic = MeshView::new(&quadratic_nodes[..sizes.nodes], &quadratic_cells).unwrap();
    assert_positive_cover(&quadratic, 1.0);

    let [a, b] = [quadratic_cells[0][0], quadratic_cells[0][1]].map(|n| CUBE[n as usize]);
    let middle = quadratic_nodes[quadratic_cells[0][4] as usize];

    for axis in 0..3 {
        assert_close(middle[axis], f64::midpoint(a[axis], b[axis]), 1e-15);
    }
}

/// Elevated quadrilaterals share the midside node of their common edge.
#[test]
fn quadrilaterals_elevate_to_serendipity_cells() {
    let nodes = [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 1.0],
    ];
    let cells = [[0_u32, 1, 4, 3], [1, 2, 5, 4]];
    let mesh = MeshView::new(&nodes, &cells).unwrap();
    let mut quadratic_nodes = [[0.0; 2]; 13];
    let mut quadratic_cells = [[0; 8]; 2];
    let mut edges = [[0; 2]; 8];
    let sizes = elevate::quadrilaterals(
        &mesh,
        Storage {
            nodes: &mut quadratic_nodes,
            cells: &mut quadratic_cells,
            edges: &mut edges,
            faces: &mut [],
        },
    )
    .unwrap();

    assert_eq!(
        sizes,
        Sizes {
            nodes: 13,
            cells: 2
        }
    );
    assert_eq!(quadratic_cells[0][5], quadratic_cells[1][7]);
    assert_positive_cover(
        &MeshView::new(&quadratic_nodes, &quadratic_cells).unwrap(),
        2.0,
    );
}
