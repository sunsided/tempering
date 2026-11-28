//! The three-node boundary face of a tetrahedral mesh.

use super::{AffineCell, ensure_not_degenerate};
use crate::vector::{cross, dot, scale, sub};
use crate::{Error, Scalar};

/// A flat triangle in space with one node per vertex.
///
/// Used to integrate boundary terms, such as a prescribed flux or traction, over a face of
/// a [`Tet4`](super::Tet4) mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Face3<S> {
    /// Vertex coordinates in node order.
    vertices: [[S; 3]; 3],
    /// Unit normal by the right-hand rule: counter-clockwise vertices seen from its tip.
    normal: [S; 3],
    /// Area of the face. Always positive.
    area: S,
}

impl<S: Scalar> Face3<S> {
    /// Builds the face from its vertex coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the vertices are collinear within the
    /// tolerance described in [`element`](super), or if a coordinate is not finite.
    pub fn new(vertices: [[S; 3]; 3]) -> Result<Self, Error> {
        let first_edge = sub(&vertices[1], &vertices[0]);
        let second_edge = sub(&vertices[2], &vertices[0]);
        let scaled_normal = cross(&first_edge, &second_edge);
        let doubled_area = dot(&scaled_normal, &scaled_normal).sqrt();

        ensure_not_degenerate(&vertices, doubled_area, 2)?;

        Ok(Self {
            vertices,
            normal: scale(&scaled_normal, S::ONE / doubled_area),
            area: doubled_area * S::from_f64(0.5),
        })
    }

    /// Returns the unit normal given by the right-hand rule.
    ///
    /// The vertices appear counter-clockwise when seen from the side the normal points to.
    #[must_use]
    pub fn normal(&self) -> [S; 3] {
        self.normal
    }
}

impl<S: Scalar> AffineCell<S, 3, 2, 3> for Face3<S> {
    fn vertices(&self) -> &[[S; 3]; 3] {
        &self.vertices
    }

    fn measure(&self) -> S {
        self.area
    }
}

#[cfg(test)]
mod tests {
    use super::Face3;
    use crate::Error;
    use crate::element::AffineCell;
    use crate::testing::{assert_all_close, assert_close};

    /// Area, centroid and normal of a right triangle lifted out of the plane `z = 2`.
    #[test]
    fn geometry_of_a_right_triangle() {
        let face = Face3::new([[0.0, 0.0, 2.0], [3.0, 0.0, 2.0], [0.0, 4.0, 2.0]]).unwrap();

        assert_close(face.measure(), 6.0, 1e-15);
        assert_all_close(&face.normal(), &[0.0, 0.0, 1.0], 1e-15);
        assert_all_close(
            &face.map([1.0 / 3.0, 1.0 / 3.0]),
            &[1.0, 4.0 / 3.0, 2.0],
            1e-15,
        );
    }

    /// Collinear and non-finite vertices are rejected.
    #[test]
    fn degenerate_faces_are_rejected() {
        let collinear = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
        let not_finite = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0]];

        assert_eq!(Face3::new(collinear), Err(Error::DegenerateElement));
        assert_eq!(Face3::new(not_finite), Err(Error::DegenerateElement));
    }
}
