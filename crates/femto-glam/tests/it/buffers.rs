//! Vertex buffers are shared with `femto`, not copied.

use femto_core::element::{AffineCell, Tri3};
use femto_core::kernel::diffusion;
use femto_core::mesh::MeshView;
use femto_glam::{as_arrays, as_arrays_mut, from_arrays, from_arrays_mut, mesh};
use glam::{DVec2, DVec3, Vec2, Vec3};

/// The views cover the same memory as the buffers they come from.
#[test]
fn views_alias_the_buffer() {
    let positions = [Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)];
    let doubles = [
        DVec2::new(1.0, 2.0),
        DVec2::new(3.0, 4.0),
        DVec2::new(5.0, 6.0),
    ];

    let arrays = as_arrays(&positions);
    let back: &[Vec3] = from_arrays(arrays);

    assert_eq!(arrays, &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert!(core::ptr::eq(
        arrays.as_ptr().cast::<Vec3>(),
        positions.as_ptr()
    ));
    assert!(core::ptr::eq(back.as_ptr(), positions.as_ptr()));
    assert_eq!(as_arrays(&doubles), &[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
    assert_eq!(as_arrays::<Vec2>(&[]), &[] as &[[f32; 2]]);
}

/// Writes through either view reach the other representation.
#[test]
fn mutable_views_write_through() {
    let mut positions = [DVec3::ZERO; 3];
    let mut nodes = [[0.0_f32; 2]; 2];

    for (index, node) in as_arrays_mut(&mut positions).iter_mut().enumerate() {
        node[index] = 1.0;
    }

    from_arrays_mut::<Vec2>(&mut nodes)[1] = Vec2::new(7.0, 8.0);

    assert_eq!(positions, [DVec3::X, DVec3::Y, DVec3::Z]);
    assert_eq!(nodes, [[0.0, 0.0], [7.0, 8.0]]);
}

/// A mesh over a `Vec2` buffer yields the same cells and kernels as one over arrays.
#[test]
fn mesh_over_a_vertex_buffer_matches_the_array_mesh() {
    let positions = [
        Vec2::new(0.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let nodes = positions.map(|position| position.to_array());
    let cells = [[0_u32, 1, 2], [0, 2, 3]];

    let shared = mesh(&positions, &cells).unwrap();
    let copied = MeshView::new(&nodes, &cells).unwrap();
    let mut from_shared = [[0.0_f32; 3]; 3];
    let mut from_copied = [[0.0_f32; 3]; 3];
    diffusion::stiffness(&shared.cell(1).unwrap(), 1.0, &mut from_shared);
    diffusion::stiffness(&copied.cell(1).unwrap(), 1.0, &mut from_copied);

    assert_eq!(shared.nodes(), copied.nodes());
    assert_eq!(shared.measure().unwrap().to_bits(), 2.0_f32.to_bits());
    assert_eq!(from_shared, from_copied);
    assert_eq!(
        Tri3::new(shared.vertices(0)).unwrap().measure().to_bits(),
        1.0_f32.to_bits()
    );
}

/// A cell that points past the end of the buffer is refused.
#[test]
fn mesh_refuses_missing_nodes() {
    let positions = [Vec3::ZERO, Vec3::X, Vec3::Y];

    assert!(mesh(&positions, &[[0_u16, 1, 2, 3]]).is_err());
}
