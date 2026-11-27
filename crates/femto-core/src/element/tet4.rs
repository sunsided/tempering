//! The four-node tetrahedron.

use super::{AffineCell, LinearSimplex, Orientation, ensure_not_degenerate};
use crate::vector::{cross, dot, scale, sub};
use crate::{Error, Scalar};

/// A straight-sided tetrahedron with one node per vertex.
///
/// Its shape functions are linear, so their gradients, and with them strains and fluxes,
/// are constant over the cell.
///
/// # Examples
///
/// ```
/// use femto_core::element::{AffineCell, LinearSimplex, Tet4};
///
/// let cell = Tet4::new([
///     [0.0_f64, 0.0, 0.0],
///     [1.0, 0.0, 0.0],
///     [0.0, 1.0, 0.0],
///     [0.0, 0.0, 3.0],
/// ])?;
///
/// assert_eq!(cell.measure(), 0.5);
/// assert_eq!(cell.gradients()[0], [-1.0, -1.0, -1.0 / 3.0]);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tet4<S> {
    /// Vertex coordinates in node order.
    vertices: [[S; 3]; 4],
    /// Shape function gradients, one per node.
    gradients: [[S; 3]; 4],
    /// Six times the signed volume: the Jacobian determinant of the reference map. Never
    /// zero.
    determinant: S,
}

impl<S: Scalar> Tet4<S> {
    /// Builds the cell from its vertex coordinates.
    ///
    /// Both vertex orders are accepted; see [`element`](super) for how orientation is
    /// handled.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the vertices are coplanar within the
    /// tolerance described in [`element`](super), or if a coordinate is not finite.
    pub fn new(vertices: [[S; 3]; 4]) -> Result<Self, Error> {
        let edges = [
            sub(&vertices[1], &vertices[0]),
            sub(&vertices[2], &vertices[0]),
            sub(&vertices[3], &vertices[0]),
        ];
        let normals = [
            cross(&edges[1], &edges[2]),
            cross(&edges[2], &edges[0]),
            cross(&edges[0], &edges[1]),
        ];
        let determinant = dot(&edges[0], &normals[0]);

        ensure_not_degenerate(&vertices, determinant.abs(), 3)?;

        let inverse = S::ONE / determinant;
        let [second, third, fourth] = normals.map(|normal| scale(&normal, inverse));
        let first = core::array::from_fn(|axis| -(second[axis] + third[axis] + fourth[axis]));

        Ok(Self {
            vertices,
            gradients: [first, second, third, fourth],
            determinant,
        })
    }
}

impl<S: Scalar> AffineCell<S, 3, 3, 4> for Tet4<S> {
    fn vertices(&self) -> &[[S; 3]; 4] {
        &self.vertices
    }

    fn measure(&self) -> S {
        self.determinant.abs() / S::from_f64(6.0)
    }
}

impl<S: Scalar> LinearSimplex<S, 3, 4> for Tet4<S> {
    fn gradients(&self) -> &[[S; 3]; 4] {
        &self.gradients
    }

    fn orientation(&self) -> Orientation {
        if self.determinant > S::ZERO {
            Orientation::Positive
        } else {
            Orientation::Negative
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Tet4;
    use crate::Error;
    use crate::element::{AffineCell, LinearSimplex, Orientation, shape_functions};
    use crate::testing::{assert_all_close, assert_close};

    /// An irregular, positively oriented tetrahedron.
    const VERTICES: [[f64; 3]; 4] = [
        [0.5, -1.0, 0.25],
        [3.0, 0.25, 0.0],
        [1.0, 2.0, -0.5],
        [1.5, 0.5, 2.0],
    ];

    /// Evaluates the linear field `1 + 2x - 3y + 4z`.
    fn linear_field(point: &[f64; 3]) -> f64 {
        1.0 + 2.0 * point[0] - 3.0 * point[1] + 4.0 * point[2]
    }

    /// Returns `VERTICES` with the last two nodes swapped, which mirrors the cell.
    fn mirrored_vertices() -> [[f64; 3]; 4] {
        [VERTICES[0], VERTICES[1], VERTICES[3], VERTICES[2]]
    }

    /// The volume is one sixth of the scalar triple product, for both vertex orders.
    #[test]
    fn measure_is_the_unsigned_volume() {
        let cell = Tet4::new(VERTICES).unwrap();
        let mirrored = Tet4::new(mirrored_vertices()).unwrap();

        assert_close(cell.measure(), 14.468_75 / 6.0, 1e-14);
        assert_close(mirrored.measure(), cell.measure(), 1e-14);
        assert_eq!(cell.orientation(), Orientation::Positive);
        assert_eq!(mirrored.orientation(), Orientation::Negative);
    }

    /// The gradients of a partition of unity sum to zero.
    #[test]
    fn gradients_sum_to_zero() {
        let cell = Tet4::new(VERTICES).unwrap();

        for axis in 0..3 {
            let sum: f64 = cell.gradients().iter().map(|gradient| gradient[axis]).sum();

            assert_close(sum, 0.0, 1e-15);
        }
    }

    /// The gradient of node `a` along the edge from node 0 to node `b` is
    /// `delta_ab - delta_a0`.
    #[test]
    #[expect(
        clippy::needless_range_loop,
        reason = "the indices are the mathematical subject of the assertion"
    )]
    fn gradients_are_dual_to_the_edges() {
        let cell = Tet4::new(VERTICES).unwrap();

        for (a, gradient) in cell.gradients().iter().enumerate() {
            for b in 1..4 {
                let along: f64 = (0..3)
                    .map(|axis| gradient[axis] * (VERTICES[b][axis] - VERTICES[0][axis]))
                    .sum();
                let expected = f64::from(u8::from(a == b)) - f64::from(u8::from(a == 0));

                assert_close(along, expected, 1e-15);
            }
        }
    }

    /// The gradients do not depend on the vertex order, apart from the permutation itself.
    #[test]
    fn gradients_are_independent_of_orientation() {
        let cell = Tet4::new(VERTICES).unwrap();
        let mirrored = Tet4::new(mirrored_vertices()).unwrap();

        assert_all_close(&cell.gradients()[0], &mirrored.gradients()[0], 1e-15);
        assert_all_close(&cell.gradients()[1], &mirrored.gradients()[1], 1e-15);
        assert_all_close(&cell.gradients()[2], &mirrored.gradients()[3], 1e-15);
        assert_all_close(&cell.gradients()[3], &mirrored.gradients()[2], 1e-15);
    }

    /// A linear field is interpolated exactly: its gradient is recovered, and so is its
    /// value at an interior point.
    #[test]
    fn linear_field_is_reproduced_exactly() {
        let cell = Tet4::new(VERTICES).unwrap();
        let nodal = VERTICES.map(|vertex| linear_field(&vertex));

        let gradient = cell.scalar_gradient(&nodal);
        let xi = [0.2, 0.3, 0.1];
        let weights = shape_functions::<f64, 3, 4>(xi);
        let interpolated: f64 = weights.iter().zip(nodal).map(|(w, v)| w * v).sum();

        assert_all_close(&gradient, &[2.0, -3.0, 4.0], 1e-14);
        assert_close(interpolated, linear_field(&cell.map(xi)), 1e-14);
    }

    /// A well-shaped tetrahedron so small that the reciprocal of its determinant overflows
    /// is rejected instead of producing infinite gradients.
    #[test]
    fn tetrahedra_with_an_overflowing_inverse_are_rejected() {
        let side = 1.0e-13_f32;
        let tiny = [
            [0.0, 0.0, 0.0],
            [side, 0.0, 0.0],
            [0.0, side, 0.0],
            [0.0, 0.0, side],
        ];
        let scaled_up = tiny.map(|vertex| vertex.map(|coordinate| coordinate * 1.0e6));

        assert_eq!(Tet4::new(tiny), Err(Error::DegenerateElement));
        assert!(Tet4::new(scaled_up).is_ok());
    }

    /// Coplanar, coincident and non-finite vertices are rejected.
    #[test]
    fn degenerate_tetrahedra_are_rejected() {
        let mut coplanar = VERTICES;
        coplanar[3] = [2.0, 1.125, -0.25];
        let mut not_finite = VERTICES;
        not_finite[2][1] = f64::NAN;

        assert_eq!(Tet4::new(coplanar), Err(Error::DegenerateElement));
        assert_eq!(Tet4::new([[1.0; 3]; 4]), Err(Error::DegenerateElement));
        assert_eq!(Tet4::new(not_finite), Err(Error::DegenerateElement));
    }
}
