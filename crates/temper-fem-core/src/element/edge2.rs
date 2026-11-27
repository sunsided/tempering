//! The two-node boundary edge of a planar mesh.

use super::{AffineCell, ensure_not_degenerate};
use crate::vector::{dot, sub};
use crate::{Error, Scalar};

/// A straight line segment in the plane with one node at each end.
///
/// Used to integrate boundary terms, such as a prescribed flux or traction, over an edge of
/// a [`Tri3`](super::Tri3) mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge2<S> {
    /// End point coordinates in node order.
    vertices: [[S; 2]; 2],
    /// Distance between the end points. Always positive.
    length: S,
}

impl<S: Scalar> Edge2<S> {
    /// Builds the edge from its end points.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the end points coincide or a coordinate is
    /// not finite.
    pub fn new(vertices: [[S; 2]; 2]) -> Result<Self, Error> {
        let direction = sub(&vertices[1], &vertices[0]);
        let length = dot(&direction, &direction).sqrt();

        ensure_not_degenerate(&vertices, length, 1)?;

        Ok(Self { vertices, length })
    }

    /// Returns the unit normal to the right of the direction from the first to the second
    /// node.
    ///
    /// For the boundary edges of a counter-clockwise domain, traversed counter-clockwise,
    /// this is the outward normal.
    #[must_use]
    pub fn right_normal(&self) -> [S; 2] {
        let direction = sub(&self.vertices[1], &self.vertices[0]);

        [direction[1] / self.length, -direction[0] / self.length]
    }
}

impl<S: Scalar> AffineCell<S, 2, 1, 2> for Edge2<S> {
    fn vertices(&self) -> &[[S; 2]; 2] {
        &self.vertices
    }

    fn measure(&self) -> S {
        self.length
    }
}

#[cfg(test)]
mod tests {
    use super::Edge2;
    use crate::Error;
    use crate::element::AffineCell;
    use crate::testing::{assert_all_close, assert_close};

    /// Length, midpoint and normal of a 3-4-5 edge.
    #[test]
    fn geometry_of_a_pythagorean_edge() {
        let edge = Edge2::new([[1.0, 1.0], [4.0, 5.0]]).unwrap();

        assert_close(edge.measure(), 5.0, 1e-15);
        assert_all_close(&edge.map([0.5]), &[2.5, 3.0], 1e-15);
        assert_all_close(&edge.right_normal(), &[0.8, -0.6], 1e-15);
    }

    /// The bottom edge of a counter-clockwise square has the outward normal pointing down.
    #[test]
    fn right_normal_points_outward_on_a_counter_clockwise_boundary() {
        let bottom = Edge2::new([[0.0, 0.0], [1.0, 0.0]]).unwrap();

        assert_all_close(&bottom.right_normal(), &[0.0, -1.0], 0.0);
    }

    /// Coincident and non-finite end points are rejected.
    #[test]
    fn degenerate_edges_are_rejected() {
        let coincident = [[2.0, 3.0], [2.0, 3.0]];
        let not_finite = [[0.0, 0.0], [f64::INFINITY, 0.0]];

        assert_eq!(Edge2::new(coincident), Err(Error::DegenerateElement));
        assert_eq!(Edge2::new(not_finite), Err(Error::DegenerateElement));
    }
}
