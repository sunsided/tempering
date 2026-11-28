//! The three-node triangle.

use super::{AffineCell, LinearSimplex, Orientation, ensure_not_degenerate};
use crate::vector::{scale, sub};
use crate::{Error, Scalar};

/// A straight-sided triangle in the plane with one node per vertex.
///
/// Its shape functions are linear, so their gradients, and with them strains and fluxes,
/// are constant over the cell.
///
/// # Examples
///
/// ```
/// use femto_core::element::{AffineCell, LinearSimplex, Tri3};
///
/// let cell = Tri3::new([[0.0_f64, 0.0], [2.0, 0.0], [0.0, 1.0]])?;
///
/// assert_eq!(cell.measure(), 1.0);
/// assert_eq!(cell.gradients()[1], [0.5, 0.0]);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tri3<S> {
    /// Vertex coordinates in node order.
    vertices: [[S; 2]; 3],
    /// Shape function gradients, one per node.
    gradients: [[S; 2]; 3],
    /// Twice the signed area: the Jacobian determinant of the reference map. Never zero.
    determinant: S,
}

impl<S: Scalar> Tri3<S> {
    /// Builds the cell from its vertex coordinates.
    ///
    /// Both vertex orders are accepted; see [`element`](super) for how orientation is
    /// handled.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the vertices are collinear within the
    /// tolerance described in [`element`](super), or if a coordinate is not finite.
    pub fn new(vertices: [[S; 2]; 3]) -> Result<Self, Error> {
        let first_edge = sub(&vertices[1], &vertices[0]);
        let second_edge = sub(&vertices[2], &vertices[0]);
        let determinant = first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0];

        ensure_not_degenerate(&vertices, determinant.abs(), 2)?;

        let inverse = S::ONE / determinant;
        let second = scale(&[second_edge[1], -second_edge[0]], inverse);
        let third = scale(&[-first_edge[1], first_edge[0]], inverse);
        let first = [-(second[0] + third[0]), -(second[1] + third[1])];

        Ok(Self {
            vertices,
            gradients: [first, second, third],
            determinant,
        })
    }
}

impl<S: Scalar> AffineCell<S, 2, 2, 3> for Tri3<S> {
    fn vertices(&self) -> &[[S; 2]; 3] {
        &self.vertices
    }

    fn measure(&self) -> S {
        self.determinant.abs() * S::from_f64(0.5)
    }
}

impl<S: Scalar> LinearSimplex<S, 2, 3> for Tri3<S> {
    fn gradients(&self) -> &[[S; 2]; 3] {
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
    use super::Tri3;
    use crate::Error;
    use crate::element::{AffineCell, LinearSimplex, Orientation};
    use crate::testing::{assert_all_close, assert_close};

    /// A scalene triangle with counter-clockwise vertices.
    const VERTICES: [[f64; 2]; 3] = [[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]];

    /// Evaluates the linear field `2 - 3x + 5y`.
    fn linear_field(point: &[f64; 2]) -> f64 {
        2.0 - 3.0 * point[0] + 5.0 * point[1]
    }

    /// The area follows the shoelace formula, for both vertex orders.
    #[test]
    fn measure_is_the_unsigned_area() {
        let cell = Tri3::new(VERTICES).unwrap();
        let mirrored = Tri3::new([VERTICES[0], VERTICES[2], VERTICES[1]]).unwrap();

        assert_close(cell.measure(), 3.4375, 1e-15);
        assert_close(mirrored.measure(), 3.4375, 1e-15);
        assert_eq!(cell.orientation(), Orientation::Positive);
        assert_eq!(mirrored.orientation(), Orientation::Negative);
    }

    /// The gradients of a partition of unity sum to zero.
    #[test]
    fn gradients_sum_to_zero() {
        let cell = Tri3::new(VERTICES).unwrap();

        for axis in 0..2 {
            let sum: f64 = cell.gradients().iter().map(|gradient| gradient[axis]).sum();

            assert_close(sum, 0.0, 1e-15);
        }
    }

    /// Each shape function is one at its own vertex and zero at the others, so the gradient
    /// of node `a` along the edge to node `b` is `delta_ab - delta_a0`.
    #[test]
    #[expect(
        clippy::needless_range_loop,
        reason = "the indices are the mathematical subject of the assertion"
    )]
    fn gradients_are_dual_to_the_edges() {
        let cell = Tri3::new(VERTICES).unwrap();

        for (a, gradient) in cell.gradients().iter().enumerate() {
            for b in 1..3 {
                let edge = [
                    VERTICES[b][0] - VERTICES[0][0],
                    VERTICES[b][1] - VERTICES[0][1],
                ];
                let along = gradient[0] * edge[0] + gradient[1] * edge[1];
                let expected = f64::from(u8::from(a == b)) - f64::from(u8::from(a == 0));

                assert_close(along, expected, 1e-15);
            }
        }
    }

    /// The gradients do not depend on the vertex order, apart from the permutation itself.
    #[test]
    fn gradients_are_independent_of_orientation() {
        let cell = Tri3::new(VERTICES).unwrap();
        let mirrored = Tri3::new([VERTICES[0], VERTICES[2], VERTICES[1]]).unwrap();

        assert_all_close(&cell.gradients()[0], &mirrored.gradients()[0], 1e-15);
        assert_all_close(&cell.gradients()[1], &mirrored.gradients()[2], 1e-15);
        assert_all_close(&cell.gradients()[2], &mirrored.gradients()[1], 1e-15);
    }

    /// A linear field is interpolated exactly: its gradient is recovered, and so is its
    /// value at an interior point.
    #[test]
    fn linear_field_is_reproduced_exactly() {
        let cell = Tri3::new(VERTICES).unwrap();
        let nodal = VERTICES.map(|vertex| linear_field(&vertex));

        let gradient = cell.scalar_gradient(&nodal);
        let xi = [0.2, 0.5];
        let weights = crate::element::shape_functions::<f64, 2, 3>(xi);
        let interpolated: f64 = weights.iter().zip(nodal).map(|(w, v)| w * v).sum();

        assert_all_close(&gradient, &[-3.0, 5.0], 1e-14);
        assert_close(interpolated, linear_field(&cell.map(xi)), 1e-14);
    }

    /// The reference vertices map to the cell's vertices.
    #[test]
    fn reference_vertices_map_to_vertices() {
        let cell = Tri3::new(VERTICES).unwrap();

        assert_all_close(&cell.map([0.0, 0.0]), &VERTICES[0], 0.0);
        assert_all_close(&cell.map([1.0, 0.0]), &VERTICES[1], 0.0);
        assert_all_close(&cell.map([0.0, 1.0]), &VERTICES[2], 0.0);
    }

    /// A well-shaped triangle so small that the reciprocal of its determinant overflows is
    /// rejected instead of producing infinite gradients. Found by the `element` fuzz target:
    /// the area of this `f32` triangle is subnormal, and `1 / det` is infinite.
    #[test]
    fn triangles_with_an_overflowing_inverse_are_rejected() {
        let side = 8.370_678_4e-21_f32;
        let tiny = [[0.0, 0.0], [0.0, side], [side, side]];
        let scaled_up = tiny.map(|vertex| vertex.map(|coordinate| coordinate * 1.0e10));

        assert_eq!(Tri3::new(tiny), Err(Error::DegenerateElement));
        assert!(Tri3::new(scaled_up).is_ok());
    }

    /// The degeneracy bound is exclusive: a triangle whose doubled area is exactly
    /// `16 * EPSILON * h^2` is rejected, and the next representable height is accepted.
    #[test]
    fn degeneracy_bound_is_exclusive() {
        let bound = 16.0 * f64::EPSILON;
        let at_bound = [[0.0, 0.0], [1.0, 0.0], [0.5, bound]];
        let above = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, f64::from_bits(bound.to_bits() + 1)],
        ];

        assert_eq!(Tri3::new(at_bound), Err(Error::DegenerateElement));
        assert!(Tri3::new(above).is_ok());
    }

    /// Collinear, coincident and non-finite vertices are rejected.
    #[test]
    fn degenerate_triangles_are_rejected() {
        let collinear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let coincident = [[1.0, 1.0]; 3];
        let sliver = [[0.0, 0.0], [1.0, 0.0], [0.5, 1e-16]];
        let not_finite = [[0.0, 0.0], [1.0, 0.0], [0.0, f64::NAN]];
        let infinite = [[0.0, 0.0], [1.0, 0.0], [0.0, f64::INFINITY]];

        for vertices in [collinear, coincident, sliver, not_finite, infinite] {
            assert_eq!(Tri3::new(vertices), Err(Error::DegenerateElement));
        }
    }

    /// The tolerance is relative: a tiny but well-shaped triangle is accepted.
    #[test]
    fn small_well_shaped_triangles_are_accepted() {
        let tiny = Tri3::new([[0.0_f32, 0.0], [1e-12, 0.0], [0.0, 1e-12]]).unwrap();

        assert!(tiny.measure() > 0.0);
    }
}
