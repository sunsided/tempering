//! Rewiring the edges of a graph: one endpoint at a time, or two edges at once.
//!
//! Edges are pairs of node indices in a caller-owned slice. Whether the graph is directed,
//! and whether self-loops or parallel edges are allowed, is up to the problem; the moves
//! report the endpoints they would create, so a problem can price or forbid them.

use crate::{Proposal, TransactionalProblem};
use rand_core::Rng;

use crate::moves::index::{below, coin, distinct_pair};

/// An edge: the indices of its two endpoints.
pub type Edge = [usize; 2];

/// A problem whose state contains a list of edges over a fixed set of nodes.
pub trait EdgeList {
    /// Returns the number of nodes. Node indices are below it.
    fn node_count(&self) -> usize;

    /// Returns the current edges.
    fn edges(&self) -> &[Edge];
}

/// Moves one endpoint of an edge to another node.
///
/// The inverse moves it back. A move with `from == to` is a no-op and touches nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rewire {
    /// Index of the edge in the edge list.
    pub edge: usize,
    /// Which endpoint moves: 0 or 1.
    pub end: usize,
    /// The node the endpoint is attached to before the move.
    pub from: usize,
    /// The node the endpoint is attached to after the move.
    pub to: usize,
}

impl Rewire {
    /// Returns the edge as it would be after the move.
    ///
    /// # Panics
    ///
    /// Panics if `edge` or `end` is out of range.
    #[must_use]
    pub fn after(&self, edges: &[Edge]) -> Edge {
        let mut edge = edges[self.edge];
        edge[self.end] = self.to;

        edge
    }

    /// Applies the move.
    ///
    /// # Panics
    ///
    /// Panics if `edge` or `end` is out of range and the move is not a no-op.
    pub fn apply(&self, edges: &mut [Edge]) {
        if self.from != self.to {
            edges[self.edge][self.end] = self.to;
        }
    }

    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        Self {
            from: self.to,
            to: self.from,
            ..*self
        }
    }
}

/// Exchanges endpoints between two edges, which keeps the degree of every node.
///
/// Edges `(u, v)` and `(x, y)` become `(u, y)` and `(x, v)`, or `(u, x)` and `(v, y)` if
/// `crossed`. This is the degree-preserving double-edge swap of network null models. Its
/// own inverse. Equal edge indices make it a no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EdgeSwap {
    /// Index of the first edge.
    pub first: usize,
    /// Index of the second edge.
    pub second: usize,
    /// Which pairing of the four endpoints the swap creates.
    pub crossed: bool,
}

impl EdgeSwap {
    /// Returns the two edges as they would be after the move, first edge first.
    ///
    /// # Panics
    ///
    /// Panics if an edge index is out of range.
    #[must_use]
    pub fn after(&self, edges: &[Edge]) -> [Edge; 2] {
        let [u, v] = edges[self.first];
        let [x, y] = edges[self.second];

        if self.first == self.second {
            return [[u, v], [x, y]];
        }

        if self.crossed {
            [[u, x], [v, y]]
        } else {
            [[u, y], [x, v]]
        }
    }

    /// Applies the move.
    ///
    /// # Panics
    ///
    /// Panics if an edge index is out of range.
    pub fn apply(&self, edges: &mut [Edge]) {
        let [first, second] = self.after(edges);
        edges[self.first] = first;
        edges[self.second] = second;
    }

    /// Returns the move that undoes this one: the move itself.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        *self
    }
}

/// Proposes to move a uniformly chosen endpoint of a uniformly chosen edge to a uniformly
/// chosen other node.
///
/// Draws three words. Without edges, or with fewer than two nodes, it proposes a no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rewirings;

impl<P> Proposal<P> for Rewirings
where
    P: EdgeList + TransactionalProblem + ?Sized,
    P::Move: From<Rewire>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let nodes = problem.node_count();
        let edges = problem.edges();
        let edge = below(rng, edges.len());
        let end = usize::from(coin(rng));
        let offset = 1 + below(rng, nodes.saturating_sub(1));

        let Some(&endpoints) = edges.get(edge) else {
            return Rewire {
                edge,
                end,
                from: 0,
                to: 0,
            }
            .into();
        };

        let from = endpoints[end];
        let to = if nodes < 2 {
            from
        } else {
            (from + offset) % nodes
        };

        Rewire {
            edge,
            end,
            from,
            to,
        }
        .into()
    }
}

/// Proposes a degree-preserving swap of two distinct, uniformly chosen edges, with a
/// uniformly chosen pairing.
///
/// Draws three words. With fewer than two edges it proposes the no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EdgeSwaps;

impl<P> Proposal<P> for EdgeSwaps
where
    P: EdgeList + TransactionalProblem + ?Sized,
    P::Move: From<EdgeSwap>,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        let (first, second) = distinct_pair(rng, problem.edges().len());
        let crossed = coin(rng);

        EdgeSwap {
            first,
            second,
            crossed,
        }
        .into()
    }
}
