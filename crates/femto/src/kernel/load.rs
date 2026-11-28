//! Consistent load vectors: the weak form `v * f`.
//!
//! The same two functions serve volume and boundary terms, because both only need shape
//! function values and a quadrature rule:
//!
//! | Term | Cell | Rule |
//! |---|---|---|
//! | heat source, body force | [`Tri3`](crate::element::Tri3), [`Tet4`](crate::element::Tet4) | [`triangle`](crate::quadrature::triangle), [`tetrahedron`](crate::quadrature::tetrahedron) |
//! | Neumann flux, traction on a 2D boundary | [`Edge2`](crate::element::Edge2) | [`line`](crate::quadrature::line) |
//! | Neumann flux, traction on a 3D boundary | [`Face3`](crate::element::Face3) | [`triangle`](crate::quadrature::triangle) |
//!
//! Neumann data enter the right-hand side only. They never touch an operator, so the same
//! load vector serves assembled and matrix-free solves.

use crate::Scalar;
use crate::element::{AffineCell, shape_functions};
use crate::quadrature::QuadraturePoint;

/// Writes the load vector of a scalar density into `out`: one value per node, the integral
/// of the node's shape function times `source` over the cell.
///
/// `source` receives the position of each quadrature point in space. Use a rule that is
/// exact for the polynomial degree of `source` plus one.
pub fn scalar<S, C, F, const D: usize, const R: usize, const N: usize>(
    cell: &C,
    rule: &[QuadraturePoint<S, R>],
    mut source: F,
    out: &mut [S; N],
) where
    S: Scalar,
    C: AffineCell<S, D, R, N>,
    F: FnMut([S; D]) -> S,
{
    let mut components = [[S::ZERO; 1]; N];

    vector(cell, rule, |position| [source(position)], &mut components);

    for (entry, component) in out.iter_mut().zip(components) {
        *entry = component[0];
    }
}

/// Writes the load vector of a vector density with `K` components into `out`: one
/// `K`-vector per node.
///
/// For a body force or a traction, `K` equals the space dimension.
pub fn vector<S, C, F, const D: usize, const R: usize, const N: usize, const K: usize>(
    cell: &C,
    rule: &[QuadraturePoint<S, R>],
    mut source: F,
    out: &mut [[S; K]; N],
) where
    S: Scalar,
    C: AffineCell<S, D, R, N>,
    F: FnMut([S; D]) -> [S; K],
{
    *out = [[S::ZERO; K]; N];

    for point in rule {
        let density = source(cell.map(point.position));
        let shape = shape_functions::<S, R, N>(point.position);
        let weight = cell.measure() * point.weight;

        for (node, &value) in out.iter_mut().zip(&shape) {
            for (entry, &component) in node.iter_mut().zip(&density) {
                *entry += weight * value * component;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{scalar, vector};
    use crate::element::{Edge2, Face3, Tri3};
    use crate::quadrature::{line, triangle};
    use crate::testing::{assert_all_close, assert_close};

    /// A constant source is shared equally between the nodes.
    #[test]
    fn constant_source_is_split_equally() {
        let cell = Tri3::new([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]]).unwrap();
        let mut load = [f64::NAN; 3];

        scalar(&cell, &triangle::degree1(), |_| 4.0, &mut load);

        assert_all_close(&load, &[4.0; 3], 1e-14);
    }

    /// A linear source on an edge gives the textbook trapezoid loads
    /// `L / 6 * (2 q0 + q1)` and `L / 6 * (q0 + 2 q1)`.
    #[test]
    fn linear_edge_load_matches_the_textbook() {
        let edge = Edge2::new([[0.0, 0.0], [6.0, 0.0]]).unwrap();
        let mut load = [0.0; 2];

        scalar(&edge, &line::degree3(), |[x, _]| 1.0 + x / 2.0, &mut load);

        assert_all_close(&load, &[6.0, 9.0], 1e-13);
    }

    /// The nodal forces of a traction add up to the traction times the face area, and the
    /// output is overwritten rather than accumulated.
    #[test]
    fn traction_resultant_equals_traction_times_area() {
        let face = Face3::new([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 1.0]]).unwrap();
        let traction = [1.0, -2.0, 0.5];
        let mut forces = [[99.0; 3]; 3];

        vector(&face, &triangle::degree2(), |_| traction, &mut forces);

        for axis in 0..3 {
            let resultant: f64 = forces.iter().map(|force| force[axis]).sum();

            assert_close(resultant, 2.0 * traction[axis], 1e-14);
        }
    }
}
