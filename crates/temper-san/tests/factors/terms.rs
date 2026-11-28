//! Factors shared by the tests.

use temper_san::factors::{Factor, View};

/// A mixed bag of integer factors over two or three variables.
///
/// Scopes may name the same variable more than once; the graph must cope with that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    /// Costs one unit if both variables hold the same value.
    Differ([usize; 2]),
    /// Costs the product of both values; may be negative.
    Product([usize; 2]),
    /// Costs the distance of the first two values plus the third value.
    Spread([usize; 3]),
}

impl Factor<i32> for Term {
    type Energy = i64;

    fn scope(&self) -> &[usize] {
        match self {
            Self::Differ(scope) | Self::Product(scope) => scope,
            Self::Spread(scope) => scope,
        }
    }

    fn energy(&self, values: &View<'_, i32>) -> i64 {
        match *self {
            Self::Differ([a, b]) => i64::from(values.get(a) == values.get(b)),
            Self::Product([a, b]) => i64::from(values.get(a)) * i64::from(values.get(b)),
            Self::Spread([a, b, c]) => {
                i64::from(values.get(a).abs_diff(values.get(b))) + i64::from(values.get(c))
            }
        }
    }
}

/// An edge of a graph to color; costs one unit if both ends have the same color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edge(pub [usize; 2]);

impl Factor<u8> for Edge {
    type Energy = i32;

    fn scope(&self) -> &[usize] {
        &self.0
    }

    fn energy(&self, colors: &View<'_, u8>) -> i32 {
        i32::from(colors.get(self.0[0]) == colors.get(self.0[1]))
    }
}

/// The 15 edges of the Petersen graph: an outer cycle, an inner pentagram and five spokes.
///
/// Every node has three neighbors. The graph can be colored with three colors and not with
/// two.
pub const PETERSEN: [Edge; 15] = [
    Edge([0, 1]),
    Edge([1, 2]),
    Edge([2, 3]),
    Edge([3, 4]),
    Edge([4, 0]),
    Edge([5, 7]),
    Edge([7, 9]),
    Edge([9, 6]),
    Edge([6, 8]),
    Edge([8, 5]),
    Edge([0, 5]),
    Edge([1, 6]),
    Edge([2, 7]),
    Edge([3, 8]),
    Edge([4, 9]),
];

/// Number of nodes of the Petersen graph.
pub const PETERSEN_NODES: usize = 10;
