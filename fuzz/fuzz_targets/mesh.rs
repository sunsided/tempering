//! Fuzzes mesh views with malformed connectivity and arbitrary coordinates.
//!
//! A mesh that [`MeshView::new`] rejects is fine. One it accepts must be safe to use: every
//! cell lookup, gather, scatter and matrix-free product either works inside its buffers or
//! reports an error, whatever the coordinates and vector lengths are.

#![no_main]

use arbitrary::Arbitrary;
use femto_core::element::{ElementNodes, LinearSimplex, SimplexVertices};
use femto_core::mesh::MeshView;
use femto_core::operator::LinearOperator;
use femto_solve::Diagonal;
use femto_solve::matrix_free::Diffusion;
use libfuzzer_sys::fuzz_target;
use temper_fuzz::capped;

/// One fuzz case: a triangle mesh, a tetrahedron mesh and the vectors to use them with.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Planar node coordinates; any float, including NaN and infinities.
    nodes_2d: Vec<[f64; 2]>,
    /// Triangle connectivity; indices may point anywhere.
    triangles: Vec<[u16; 3]>,
    /// Spatial node coordinates in single precision.
    nodes_3d: Vec<[f32; 3]>,
    /// Tetrahedron connectivity; indices may point anywhere.
    tetrahedra: Vec<[u16; 4]>,
    /// Length of the global vectors, which may or may not match the mesh.
    vector_len: u8,
    /// Value the global vectors are filled with.
    fill: f64,
}

/// Exercises every accessor of an accepted mesh with vectors of `vector_len` entries.
fn exercise<S, const D: usize, const N: usize>(
    nodes: &[[S; D]],
    cells: &[[u16; N]],
    vector_len: usize,
    fill: S,
) where
    S: femto_core::Scalar,
    [[S; D]; N]: SimplexVertices<S, D, N> + ElementNodes<S, D, N>,
    <[[S; D]; N] as SimplexVertices<S, D, N>>::Cell: LinearSimplex<S, D, N>,
{
    let Ok(mesh) = MeshView::new(capped(nodes), capped(cells)) else {
        return;
    };
    let global = vec![fill; vector_len];
    let mut out = vec![S::ZERO; vector_len];

    for cell in 0..mesh.cell_count() {
        assert!(
            mesh.cell_nodes(cell)
                .iter()
                .all(|&node| node < mesh.node_count())
        );
        let _vertices = mesh.vertices(cell);

        if let Ok(simplex) = mesh.cell(cell) {
            assert_usable(&simplex);
        }

        if let Ok(local) = mesh.gather::<2>(cell, &global) {
            assert_eq!(mesh.scatter_add(cell, &local, &mut out), Ok(()));
        }
    }

    let _measure = mesh.measure();
    let operator = Diffusion::new(mesh, fill);
    let applied = operator.apply(&global, &mut out, &mut []);
    let _diagonal = operator.diagonal(&mut out);

    assert!(applied.is_err() || vector_len == mesh.node_count());
}

/// Checks that a cell the mesh handed out as valid has finite, positive geometry.
fn assert_usable<S, C, const D: usize, const N: usize>(cell: &C)
where
    S: femto_core::Scalar,
    C: LinearSimplex<S, D, N>,
{
    assert!(cell.measure().is_finite() && cell.measure() > S::ZERO);
    assert!(
        cell.gradients()
            .iter()
            .flatten()
            .all(|entry| entry.is_finite())
    );
}

fuzz_target!(|input: Input| {
    let vector_len = usize::from(input.vector_len);

    exercise(&input.nodes_2d, &input.triangles, vector_len, input.fill);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "any float is a valid fill value, rounded or not"
    )]
    exercise(
        &input.nodes_3d,
        &input.tetrahedra,
        vector_len,
        input.fill as f32,
    );
});
