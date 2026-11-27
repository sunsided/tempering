//! Kani proof harnesses for buffer bounds in the mesh and boundary kernels.
//!
//! Compiled only by `cargo kani`, which sets `cfg(kani)`. [`MeshView::new`] checks the
//! connectivity once, and every later access indexes without a second check. The harnesses
//! prove that this is enough: for every connectivity the constructor accepts, no gather,
//! scatter or vertex lookup reads or writes outside its slices, and every mismatched length
//! is reported instead. Run with `task verify:kani`.

use crate::boundary::DofMask;
use crate::element::shape_functions;
use crate::mesh::MeshView;
use crate::{Error, Index};

/// Number of nodes of the proven meshes.
const NODES: usize = 3;

/// Number of cells of the proven meshes.
const CELLS: usize = 2;

/// Degrees of freedom per node in the gather and scatter proofs.
const COMPONENTS: usize = 2;

/// Returns any triangle connectivity, valid or not.
fn any_cells() -> [[u16; 3]; CELLS] {
    kani::any()
}

/// Returns any cell number of the proven meshes.
fn any_cell() -> usize {
    let cell: usize = kani::any();
    kani::assume(cell < CELLS);

    cell
}

/// The constructor accepts a connectivity exactly if every index names a node.
#[kani::proof]
#[kani::unwind(8)]
fn mesh_view_accepts_exactly_the_in_range_connectivities() {
    let nodes = [[0.0_f32; 2]; NODES];
    let cells = any_cells();
    let in_range = cells
        .iter()
        .flatten()
        .all(|&node| usize::from(node) < NODES);

    assert!(MeshView::new(&nodes, &cells).is_ok() == in_range);
}

/// Looking up the nodes and vertices of a cell of an accepted mesh stays inside the node
/// array.
#[kani::proof]
#[kani::unwind(8)]
fn vertex_lookup_stays_in_bounds() {
    let nodes = [[0.0_f32; 2]; NODES];
    let cells = any_cells();

    if let Ok(mesh) = MeshView::new(&nodes, &cells) {
        let cell = any_cell();

        assert!(mesh.cell_nodes(cell).iter().all(|&node| node < NODES));
        let _vertices = mesh.vertices(cell);
    }
}

/// Gathering from a global vector of any length reads inside it or reports the mismatch.
#[kani::proof]
#[kani::unwind(8)]
fn gather_stays_in_bounds() {
    let nodes = [[0.0_f32; 2]; NODES];
    let cells = any_cells();
    let global = [0.0_f32; NODES * COMPONENTS + 2];
    let len: usize = kani::any();
    kani::assume(len <= global.len());

    if let Ok(mesh) = MeshView::new(&nodes, &cells) {
        let gathered = mesh.gather::<COMPONENTS>(any_cell(), &global[..len]);

        assert!(gathered.is_ok() == (len == NODES * COMPONENTS));
    }
}

/// Scattering into a global vector of any length writes inside it or reports the mismatch.
#[kani::proof]
#[kani::unwind(8)]
fn scatter_stays_in_bounds() {
    let nodes = [[0.0_f32; 2]; NODES];
    let cells = any_cells();
    let local = [[1.0_f32; COMPONENTS]; 3];
    let mut global = [0.0_f32; NODES * COMPONENTS + 2];
    let len: usize = kani::any();
    kani::assume(len <= global.len());

    if let Ok(mesh) = MeshView::new(&nodes, &cells) {
        let scattered = mesh.scatter_add(any_cell(), &local, &mut global[..len]);

        assert!(scattered.is_ok() == (len == NODES * COMPONENTS));
    }

    assert!(global[len..].iter().all(|&entry| entry == 0.0));
}

/// A mask applied to vectors of any length touches only matching ones, and only the
/// constrained entries of those.
#[kani::proof]
#[kani::unwind(8)]
fn mask_stays_in_bounds() {
    let flags: [bool; 4] = kani::any();
    let mask = DofMask::new(&flags);
    let prescribed = [7.0_f32; 6];
    let mut vector = [1.0_f32; 6];
    let (prescribed_len, vector_len): (usize, usize) = (kani::any(), kani::any());
    kani::assume(prescribed_len <= prescribed.len() && vector_len <= vector.len());

    let imposed = mask.impose(&prescribed[..prescribed_len], &mut vector[..vector_len]);

    assert!(imposed.is_ok() == (prescribed_len == flags.len() && vector_len == flags.len()));

    if imposed.is_ok() {
        assert!(
            flags
                .iter()
                .zip(&vector)
                .all(|(&constrained, &entry)| entry == if constrained { 7.0 } else { 1.0 })
        );
    } else {
        assert!(matches!(imposed, Err(Error::DimensionMismatch { .. })));
        assert!(vector.iter().all(|&entry| entry == 1.0));
    }
}

/// Index conversions round-trip for every value that fits and refuse every value that does
/// not.
#[kani::proof]
fn index_conversions_are_checked() {
    let value: usize = kani::any();

    match <u16 as Index>::from_usize(value) {
        Some(index) => assert!(index.to_usize() == value),
        None => assert!(value > usize::from(u16::MAX)),
    }
}

/// The shape functions of a triangle are written inside their array for any coordinates.
#[kani::proof]
#[kani::unwind(4)]
fn shape_functions_fill_every_node() {
    let xi: [f32; 2] = kani::any();
    kani::assume(xi.iter().all(|coordinate| coordinate.is_finite()));

    let values: [f32; 3] = shape_functions(xi);

    assert!(values[1] == xi[0] && values[2] == xi[1]);
}
