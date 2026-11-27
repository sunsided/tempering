//! Reference shape functions of the isoparametric element families.
//!
//! A shape family is a zero-sized marker type that knows its reference domain, its nodes
//! on that domain, its shape functions and their derivatives, and the quadrature rules
//! that integrate its stiffness and mass terms exactly on an undistorted cell. It knows
//! nothing about a concrete cell; [`Isoparametric`](super::Isoparametric) and
//! [`Facet`](super::Facet) combine a family with node coordinates.
//!
//! | Family | `R` | Nodes | Reference domain | Polynomial space |
//! |---|---|---|---|---|
//! | [`Line2`] | 1 | 2 | `[0, 1]` | linear |
//! | [`Line3`] | 1 | 3 | `[0, 1]` | quadratic |
//! | [`Tri3`] | 2 | 3 | unit triangle | linear |
//! | [`Tri6`] | 2 | 6 | unit triangle | quadratic |
//! | [`Quad4`] | 2 | 4 | `[-1, 1]^2` | bilinear |
//! | [`Quad8`] | 2 | 8 | `[-1, 1]^2` | quadratic serendipity |
//! | [`Tet4`] | 3 | 4 | unit tetrahedron | linear |
//! | [`Tet10`] | 3 | 10 | unit tetrahedron | quadratic |
//! | [`Hex8`] | 3 | 8 | `[-1, 1]^3` | trilinear |
//!
//! Simplex families use the reference simplex of [`quadrature`](crate::quadrature) (first
//! vertex at the origin, vertex `i + 1` at the unit point of axis `i`); tensor-product
//! families use the cube `[-1, 1]^R` of [`quadrature::square`](crate::quadrature::square)
//! and [`quadrature::cube`](crate::quadrature::cube).
//!
//! # Node order
//!
//! Corners come first, in the order of the linear family, then one node per edge. The
//! orders match VTK and Gmsh:
//!
//! - [`Line3`]: ends `0, 1`, then the midpoint `2`.
//! - [`Tri6`]: corners `0, 1, 2`, then the midpoints of the edges `0-1`, `1-2`, `2-0`.
//! - [`Tet10`]: corners `0..4`, then the midpoints of `0-1`, `1-2`, `0-2`, `0-3`, `1-3`,
//!   `2-3`.
//! - [`Quad4`]: corners `(-1, -1)`, `(1, -1)`, `(1, 1)`, `(-1, 1)`, counter-clockwise.
//! - [`Quad8`]: the corners of [`Quad4`], then the midpoints of the edges `0-1`, `1-2`,
//!   `2-3`, `3-0`.
//! - [`Hex8`]: the corners of [`Quad4`] at `z = -1`, then the same four at `z = 1`.

mod simplex;
mod tensor;

pub use simplex::{Line2, Line3, Tet4, Tet10, Tri3, Tri6};
pub use tensor::{Hex8, Quad4, Quad8};

use crate::Scalar;
use crate::quadrature::QuadraturePoint;

/// A family of shape functions on a reference domain of dimension `R` with `N` nodes.
pub trait Shape<const R: usize, const N: usize> {
    /// The length, area or volume of the reference domain.
    ///
    /// Quadrature weights sum to one, so the integral over a cell is
    /// `sum(weight * |det J| * REFERENCE_MEASURE * f)`.
    const REFERENCE_MEASURE: f64;

    /// The rule that integrates the stiffness terms of this family exactly on a cell whose
    /// map is affine (simplices) or a parallelepiped (tensor products).
    type StiffnessRule<S: Scalar>: AsRef<[QuadraturePoint<S, R>]>;

    /// The rule that integrates the products of two shape functions exactly on such a cell.
    /// It also serves load vectors with smooth data.
    type MassRule<S: Scalar>: AsRef<[QuadraturePoint<S, R>]>;

    /// Returns the [stiffness rule](Self::StiffnessRule).
    #[must_use]
    fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S>;

    /// Returns the [mass rule](Self::MassRule).
    #[must_use]
    fn mass_rule<S: Scalar>() -> Self::MassRule<S>;

    /// Returns the reference coordinates of every node, in node order.
    #[must_use]
    fn nodes<S: Scalar>() -> [[S; R]; N];

    /// Returns the reference coordinates of the centroid of the reference domain.
    #[must_use]
    fn centroid<S: Scalar>() -> [S; R];

    /// Evaluates every shape function at the reference point `xi`.
    ///
    /// The values sum to one, and shape function `a` is one at node `a` and zero at all
    /// other nodes.
    #[must_use]
    fn values<S: Scalar>(xi: [S; R]) -> [S; N];

    /// Evaluates the derivatives of every shape function with respect to the reference
    /// coordinates at `xi`. Entry `[a][r]` is the derivative of function `a` along `xi[r]`.
    #[must_use]
    fn derivatives<S: Scalar>(xi: [S; R]) -> [[S; R]; N];
}

#[cfg(test)]
mod tests {
    use super::{Hex8, Line2, Line3, Quad4, Quad8, Shape, Tet4, Tet10, Tri3, Tri6};
    use crate::testing::assert_close;

    /// Step of the central differences that check the derivatives.
    const STEP: f64 = 1e-6;

    /// Asserts the Kronecker property at the nodes, the partition of unity at a generic
    /// point, and that the derivatives match central differences of the values.
    fn assert_consistent<F: Shape<R, N>, const R: usize, const N: usize>(probe: [f64; R]) {
        for (a, node) in F::nodes::<f64>().into_iter().enumerate() {
            for (b, value) in F::values(node).into_iter().enumerate() {
                assert_close(value, f64::from(u8::from(a == b)), 1e-14);
            }
        }

        assert_close(F::values(probe).iter().sum(), 1.0, 1e-14);
        assert_derivatives_match::<F, R, N>(probe);
    }

    /// Asserts that the analytic derivatives at `probe` match central differences.
    fn assert_derivatives_match<F: Shape<R, N>, const R: usize, const N: usize>(probe: [f64; R]) {
        let derivatives = F::derivatives(probe);

        for axis in 0..R {
            let mut forward = probe;
            let mut backward = probe;
            forward[axis] += STEP;
            backward[axis] -= STEP;

            let ahead = F::values(forward);
            let behind = F::values(backward);

            for (a, derivative) in derivatives.iter().enumerate() {
                let numeric = (ahead[a] - behind[a]) / (2.0 * STEP);

                assert_close(derivative[axis], numeric, 1e-8);
            }
        }
    }

    /// Asserts that the derivatives sum to zero, the derivative of the partition of unity.
    fn assert_derivatives_sum_to_zero<F: Shape<R, N>, const R: usize, const N: usize>(
        probe: [f64; R],
    ) {
        for axis in 0..R {
            let sum: f64 = F::derivatives(probe).iter().map(|d| d[axis]).sum();

            assert_close(sum, 0.0, 1e-13);
        }
    }

    /// Asserts that the reference rules sum to one and the centroid is inside the domain.
    fn assert_rules_are_normalized<F: Shape<R, N>, const R: usize, const N: usize>() {
        let stiffness: f64 = F::stiffness_rule::<f64>()
            .as_ref()
            .iter()
            .map(|p| p.weight)
            .sum();
        let mass: f64 = F::mass_rule::<f64>()
            .as_ref()
            .iter()
            .map(|p| p.weight)
            .sum();

        assert_close(stiffness, 1.0, 1e-14);
        assert_close(mass, 1.0, 1e-14);
        assert!(
            F::values(F::centroid::<f64>())
                .iter()
                .all(|value| value.is_finite())
        );
    }

    /// Every family satisfies the Kronecker property, the partition of unity, and has
    /// derivatives that agree with finite differences.
    #[test]
    fn families_are_consistent() {
        assert_consistent::<Line2, 1, 2>([0.3]);
        assert_consistent::<Line3, 1, 3>([0.3]);
        assert_consistent::<Tri3, 2, 3>([0.2, 0.3]);
        assert_consistent::<Tri6, 2, 6>([0.2, 0.3]);
        assert_consistent::<Tet4, 3, 4>([0.2, 0.3, 0.1]);
        assert_consistent::<Tet10, 3, 10>([0.2, 0.3, 0.1]);
        assert_consistent::<Quad4, 2, 4>([0.3, -0.6]);
        assert_consistent::<Quad8, 2, 8>([0.3, -0.6]);
        assert_consistent::<Hex8, 3, 8>([0.3, -0.6, 0.45]);
    }

    /// The derivatives of a partition of unity sum to zero.
    #[test]
    fn derivatives_sum_to_zero() {
        assert_derivatives_sum_to_zero::<Line3, 1, 3>([0.7]);
        assert_derivatives_sum_to_zero::<Tri6, 2, 6>([0.1, 0.6]);
        assert_derivatives_sum_to_zero::<Tet10, 3, 10>([0.1, 0.6, 0.2]);
        assert_derivatives_sum_to_zero::<Quad8, 2, 8>([-0.9, 0.2]);
        assert_derivatives_sum_to_zero::<Hex8, 3, 8>([-0.9, 0.2, 0.5]);
    }

    /// The rules of every family are normalized.
    #[test]
    fn rules_are_normalized() {
        assert_rules_are_normalized::<Line2, 1, 2>();
        assert_rules_are_normalized::<Line3, 1, 3>();
        assert_rules_are_normalized::<Tri3, 2, 3>();
        assert_rules_are_normalized::<Tri6, 2, 6>();
        assert_rules_are_normalized::<Tet4, 3, 4>();
        assert_rules_are_normalized::<Tet10, 3, 10>();
        assert_rules_are_normalized::<Quad4, 2, 4>();
        assert_rules_are_normalized::<Quad8, 2, 8>();
        assert_rules_are_normalized::<Hex8, 3, 8>();
    }

    /// Asserts that interpolating the reference coordinates from the nodes recovers them
    /// at `probe`: the families reproduce every linear function.
    fn assert_reproduces_coordinates<F: Shape<R, N>, const R: usize, const N: usize>(
        probe: [f64; R],
    ) {
        let values = F::values(probe);
        let nodes = F::nodes::<f64>();

        for (axis, &expected) in probe.iter().enumerate() {
            let interpolated: f64 = values
                .iter()
                .zip(&nodes)
                .map(|(value, node)| value * node[axis])
                .sum();

            assert_close(interpolated, expected, 1e-14);
        }
    }

    /// Every family reproduces linear functions, the condition for passing a patch test.
    #[test]
    fn families_reproduce_the_coordinates() {
        assert_reproduces_coordinates::<Line3, 1, 3>([0.15]);
        assert_reproduces_coordinates::<Tri6, 2, 6>([0.15, 0.35]);
        assert_reproduces_coordinates::<Tet10, 3, 10>([0.15, 0.35, 0.2]);
        assert_reproduces_coordinates::<Quad4, 2, 4>([0.15, 0.35]);
        assert_reproduces_coordinates::<Quad8, 2, 8>([0.15, -0.35]);
        assert_reproduces_coordinates::<Hex8, 3, 8>([0.15, -0.35, 0.8]);
    }
}
