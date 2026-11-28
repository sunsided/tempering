//! Fuzzes the sparsity-pattern builder and the assembly on top of it.
//!
//! The builder gets arbitrary connectivity, node counts, components per node and buffer
//! sizes. It must either report the input or produce a pattern that a CSR view accepts and
//! that holds an entry for every pair of degrees of freedom that share a cell, which is
//! exactly what assembly relies on when it adds element matrices without checking first.

#![no_main]

use arbitrary::Arbitrary;
use femto::mesh::MeshView;
use femto::solve::csr::{build_pattern, pattern_capacity};
use femto::solve::{CsrMut, CsrView, assembly};
use libfuzzer_sys::fuzz_target;
use tempering_fuzz::capped;

/// One fuzz case: connectivity, problem size and the sizes of the output buffers.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Triangle connectivity; indices may exceed `nodes`.
    cells: Vec<[u16; 3]>,
    /// Number of nodes the caller claims.
    nodes: u8,
    /// Degrees of freedom per node; zero is allowed.
    components: u8,
    /// Slack added to (or, wrapped, removed from) the exact offset buffer length.
    offsets_slack: u8,
    /// Length of the column buffer.
    columns_len: u16,
    /// Node coordinates for the assembly; any float.
    coordinates: Vec<[f64; 2]>,
}

/// Returns `true` if every pair of degrees of freedom that share a cell is in the pattern.
fn couples_every_cell(view: &CsrView<'_, f64, u16>, cells: &[[u16; 3]], components: usize) -> bool {
    cells.iter().all(|cell| {
        cell.iter().all(|&row_node| {
            cell.iter().all(|&col_node| {
                (0..components).all(|i| {
                    (0..components).all(|j| {
                        let row = usize::from(row_node) * components + i;
                        let column = usize::from(col_node) * components + j;

                        view.get(row, column).is_some()
                    })
                })
            })
        })
    })
}

/// Assembles a diffusion matrix into a scalar pattern; it must fit the pattern exactly.
fn assemble(input: &Input, cells: &[[u16; 3]], offsets: &[u16], columns: &[u16]) {
    let mut coordinates = input.coordinates.clone();
    coordinates.resize(usize::from(input.nodes), [0.0, 0.0]);
    let mut values = vec![0.0; columns.len()];
    let mesh = MeshView::new(&coordinates, cells).expect("the builder checked the indices");
    let mut matrix = CsrMut::new(offsets, columns, &mut values).expect("the pattern is valid");

    let assembled = assembly::diffusion(&mesh, 1.0, &mut matrix);

    assert!(matches!(
        assembled,
        Ok(()) | Err(femto::solve::Error::DegenerateElement)
    ));
}

fuzz_target!(|input: Input| {
    let cells = capped(&input.cells);
    let (nodes, components) = (usize::from(input.nodes), usize::from(input.components % 4));
    let rows = nodes * components;
    let offsets_len = (rows + 1 + usize::from(input.offsets_slack % 3)).saturating_sub(1);
    let mut offsets = vec![0_u16; offsets_len];
    let mut columns = vec![0_u16; usize::from(input.columns_len)];

    let Ok(entries) = build_pattern(cells, nodes, components, &mut offsets, &mut columns) else {
        return;
    };

    assert_eq!(offsets.len(), rows + 1);
    assert!(entries <= pattern_capacity::<3>(cells.len(), components));
    assert!(
        cells
            .iter()
            .flatten()
            .all(|&node| usize::from(node) < nodes)
    );

    let values = vec![0.0_f64; entries];
    let view = CsrView::new(&offsets, &columns[..entries], &values)
        .expect("a built pattern must pass validation");

    assert!(couples_every_cell(&view, cells, components));

    if components == 1 {
        assemble(&input, cells, &offsets, &columns[..entries]);
    }
});
