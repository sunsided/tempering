//! Bilinear, trilinear and serendipity shape families on the reference cube `[-1, 1]^R`.

use super::Shape;
use crate::Scalar;
use crate::quadrature::{QuadraturePoint, cube, square};

/// Signs of the four corners of the reference square, counter-clockwise from `(-1, -1)`.
const SQUARE_CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

/// Reference coordinates of the four midside nodes of a [`Quad8`], in node order.
const SQUARE_MIDPOINTS: [[f64; 2]; 4] = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];

/// Signs of the eight corners of the reference cube: the square at `z = -1`, then at
/// `z = 1`.
const CUBE_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Bilinear shape functions on `[-1, 1]^2`: `(1 + xi xi_a)(1 + eta eta_a) / 4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Quad4;

/// Eight-node serendipity shape functions on `[-1, 1]^2`: complete quadratics plus
/// `xi^2 eta` and `xi eta^2`, without the interior node of the full biquadratic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Quad8;

/// Trilinear shape functions on `[-1, 1]^3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Hex8;

impl Shape<2, 4> for Quad4 {
    const REFERENCE_MEASURE: f64 = 4.0;

    type StiffnessRule<S: Scalar> = [QuadraturePoint<S, 2>; 4];
    type MassRule<S: Scalar> = [QuadraturePoint<S, 2>; 4];

    fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S> {
        square::gauss2()
    }

    fn mass_rule<S: Scalar>() -> Self::MassRule<S> {
        square::gauss2()
    }

    fn nodes<S: Scalar>() -> [[S; 2]; 4] {
        SQUARE_CORNERS.map(|corner| corner.map(S::from_f64))
    }

    fn centroid<S: Scalar>() -> [S; 2] {
        [S::ZERO; 2]
    }

    fn values<S: Scalar>(xi: [S; 2]) -> [S; 4] {
        multilinear_values(xi, &SQUARE_CORNERS)
    }

    fn derivatives<S: Scalar>(xi: [S; 2]) -> [[S; 2]; 4] {
        multilinear_derivatives(xi, &SQUARE_CORNERS)
    }
}

impl Shape<3, 8> for Hex8 {
    const REFERENCE_MEASURE: f64 = 8.0;

    type StiffnessRule<S: Scalar> = [QuadraturePoint<S, 3>; 8];
    type MassRule<S: Scalar> = [QuadraturePoint<S, 3>; 8];

    fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S> {
        cube::gauss2()
    }

    fn mass_rule<S: Scalar>() -> Self::MassRule<S> {
        cube::gauss2()
    }

    fn nodes<S: Scalar>() -> [[S; 3]; 8] {
        CUBE_CORNERS.map(|corner| corner.map(S::from_f64))
    }

    fn centroid<S: Scalar>() -> [S; 3] {
        [S::ZERO; 3]
    }

    fn values<S: Scalar>(xi: [S; 3]) -> [S; 8] {
        multilinear_values(xi, &CUBE_CORNERS)
    }

    fn derivatives<S: Scalar>(xi: [S; 3]) -> [[S; 3]; 8] {
        multilinear_derivatives(xi, &CUBE_CORNERS)
    }
}

impl Shape<2, 8> for Quad8 {
    const REFERENCE_MEASURE: f64 = 4.0;

    type StiffnessRule<S: Scalar> = [QuadraturePoint<S, 2>; 9];
    type MassRule<S: Scalar> = [QuadraturePoint<S, 2>; 9];

    fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S> {
        square::gauss3()
    }

    fn mass_rule<S: Scalar>() -> Self::MassRule<S> {
        square::gauss3()
    }

    fn nodes<S: Scalar>() -> [[S; 2]; 8] {
        core::array::from_fn(|node| serendipity_node(node).map(S::from_f64))
    }

    fn centroid<S: Scalar>() -> [S; 2] {
        [S::ZERO; 2]
    }

    fn values<S: Scalar>(xi: [S; 2]) -> [S; 8] {
        core::array::from_fn(|node| {
            let [xa, ya] = serendipity_node(node).map(S::from_f64);

            serendipity_value(xi, xa, ya)
        })
    }

    fn derivatives<S: Scalar>(xi: [S; 2]) -> [[S; 2]; 8] {
        core::array::from_fn(|node| {
            let [xa, ya] = serendipity_node(node).map(S::from_f64);

            serendipity_derivative(xi, xa, ya)
        })
    }
}

/// Returns the reference coordinates of node `node` of a [`Quad8`].
fn serendipity_node(node: usize) -> [f64; 2] {
    if node < 4 {
        SQUARE_CORNERS[node]
    } else {
        SQUARE_MIDPOINTS[node - 4]
    }
}

/// Evaluates the serendipity function of the node at `(xa, ya)`.
///
/// Corners: `(1 + x xa)(1 + y ya)(x xa + y ya - 1) / 4`. Midpoints with `xa = 0`:
/// `(1 - x^2)(1 + y ya) / 2`; with `ya = 0`: `(1 + x xa)(1 - y^2) / 2`.
fn serendipity_value<S: Scalar>([x, y]: [S; 2], xa: S, ya: S) -> S {
    let half = S::from_f64(0.5);
    let quarter = S::from_f64(0.25);

    if xa == S::ZERO {
        half * (S::ONE - x * x) * (S::ONE + y * ya)
    } else if ya == S::ZERO {
        half * (S::ONE + x * xa) * (S::ONE - y * y)
    } else {
        quarter * (S::ONE + x * xa) * (S::ONE + y * ya) * (x * xa + y * ya - S::ONE)
    }
}

/// Differentiates [`serendipity_value`] with respect to both reference coordinates.
fn serendipity_derivative<S: Scalar>([x, y]: [S; 2], xa: S, ya: S) -> [S; 2] {
    let half = S::from_f64(0.5);
    let quarter = S::from_f64(0.25);
    let two = S::from_f64(2.0);

    if xa == S::ZERO {
        [-x * (S::ONE + y * ya), half * ya * (S::ONE - x * x)]
    } else if ya == S::ZERO {
        [half * xa * (S::ONE - y * y), -y * (S::ONE + x * xa)]
    } else {
        [
            quarter * xa * (S::ONE + y * ya) * (two * x * xa + y * ya),
            quarter * ya * (S::ONE + x * xa) * (x * xa + two * y * ya),
        ]
    }
}

/// Evaluates the multilinear functions `prod_i (1 + xi_i s_i) / 2` for corners with signs
/// `s`.
fn multilinear_values<S: Scalar, const R: usize, const N: usize>(
    xi: [S; R],
    corners: &[[f64; R]; N],
) -> [S; N] {
    let half = S::from_f64(0.5);

    corners.map(|signs| {
        xi.iter()
            .zip(signs)
            .fold(S::ONE, |product, (&coordinate, sign)| {
                product * half * (S::ONE + coordinate * S::from_f64(sign))
            })
    })
}

/// Differentiates [`multilinear_values`]: along axis `j` the factor of `j` becomes
/// `s_j / 2`.
fn multilinear_derivatives<S: Scalar, const R: usize, const N: usize>(
    xi: [S; R],
    corners: &[[f64; R]; N],
) -> [[S; R]; N] {
    let half = S::from_f64(0.5);

    corners.map(|signs| {
        core::array::from_fn(|axis| {
            xi.iter().zip(signs).enumerate().fold(
                S::ONE,
                |product, (other, (&coordinate, sign))| {
                    let sign = S::from_f64(sign);
                    let factor = if other == axis {
                        half * sign
                    } else {
                        half * (S::ONE + coordinate * sign)
                    };

                    product * factor
                },
            )
        })
    })
}
