//! Graph moves keep degrees where they promise to and undo exactly.

use proptest::prelude::*;
use temper_san::moves::{Edge, EdgeSwap, Rewire};

/// Returns the degree of every node below `nodes`.
fn degrees(edges: &[Edge], nodes: usize) -> Vec<usize> {
    let mut degree = vec![0; nodes];

    for &[a, b] in edges {
        degree[a] += 1;
        degree[b] += 1;
    }

    degree
}

/// Six nodes and between two and eight edges over them.
fn edges() -> impl Strategy<Value = Vec<Edge>> {
    proptest::collection::vec((0_usize..6, 0_usize..6).prop_map(|(a, b)| [a, b]), 2..8)
}

proptest! {
    /// Double-edge swaps keep every degree and undo themselves.
    #[test]
    fn edge_swaps_keep_degrees(edges in edges(), first in 0_usize..8, second in 0_usize..8, crossed: bool) {
        let swap = EdgeSwap { first: first % edges.len(), second: second % edges.len(), crossed };
        let mut changed = edges.clone();
        swap.apply(&mut changed);

        prop_assert_eq!(degrees(&changed, 6), degrees(&edges, 6));

        swap.inverse().apply(&mut changed);
        prop_assert_eq!(changed, edges);
    }

    /// Rewiring changes exactly one endpoint and undoes exactly.
    #[test]
    fn rewiring_round_trips(edges in edges(), edge in 0_usize..8, end in 0_usize..2, to in 0_usize..6) {
        let edge = edge % edges.len();
        let rewire = Rewire { edge, end, from: edges[edge][end], to };
        let mut changed = edges.clone();

        prop_assert_eq!(rewire.after(&edges)[end], to);
        rewire.apply(&mut changed);
        prop_assert_eq!(changed[edge], rewire.after(&edges));

        rewire.inverse().apply(&mut changed);
        prop_assert_eq!(changed, edges);
    }
}
