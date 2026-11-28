//! Linear and quadratic shape families on the reference simplices.
//!
//! All six families are written in barycentric coordinates `L`: on a reference simplex of
//! dimension `R`, `L[0] = 1 - sum(xi)` and `L[i + 1] = xi[i]`. Linear families use `L`
//! directly. Quadratic families have `L[k] * (2 L[k] - 1)` at corner `k` and
//! `4 L[a] L[b]` at the midpoint of edge `a-b`.

use super::Shape;
use crate::Scalar;
use crate::element::shape_functions;
use crate::quadrature::{QuadraturePoint, line, tetrahedron, triangle};

/// The edges of a [`Line3`], by corner pair, in node order.
const LINE_EDGES: [[usize; 2]; 1] = [[0, 1]];

/// The edges of a [`Tri6`], by corner pair, in node order.
const TRIANGLE_EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

/// The edges of a [`Tet10`], by corner pair, in node order.
const TETRAHEDRON_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

/// Linear shape functions on the reference line `[0, 1]`: `1 - x` and `x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Line2;

/// Quadratic shape functions on the reference line `[0, 1]`, with the midpoint as third
/// node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Line3;

/// Linear shape functions on the reference triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Tri3;

/// Quadratic shape functions on the reference triangle, with three corner and three
/// midside nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Tri6;

/// Linear shape functions on the reference tetrahedron.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Tet4;

/// Quadratic shape functions on the reference tetrahedron, with four corner and six
/// midside nodes.
///
/// The stiffness rule is the four-point degree-2 rule, exact on straight-sided cells. On a
/// cell with curved edges `det(J) * grad(N)` is cubic, so the patch test then holds to the
/// accuracy of that rule rather than to rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Tet10;

/// Implements [`Shape`] for a linear simplex family.
macro_rules! linear_simplex {
    ($family:ty, $r:literal, $n:literal, $measure:expr, $stiffness:path, $ks:literal, $mass:path, $km:literal) => {
        impl Shape<$r, $n> for $family {
            const REFERENCE_MEASURE: f64 = $measure;

            type StiffnessRule<S: Scalar> = [QuadraturePoint<S, $r>; $ks];
            type MassRule<S: Scalar> = [QuadraturePoint<S, $r>; $km];

            fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S> {
                $stiffness()
            }

            fn mass_rule<S: Scalar>() -> Self::MassRule<S> {
                $mass()
            }

            fn nodes<S: Scalar>() -> [[S; $r]; $n] {
                corners()
            }

            fn centroid<S: Scalar>() -> [S; $r] {
                simplex_centroid()
            }

            fn values<S: Scalar>(xi: [S; $r]) -> [S; $n] {
                shape_functions(xi)
            }

            fn derivatives<S: Scalar>(_xi: [S; $r]) -> [[S; $r]; $n] {
                barycentric_derivatives()
            }
        }
    };
}

/// Implements [`Shape`] for a quadratic simplex family with the given edge table.
macro_rules! quadratic_simplex {
    ($family:ty, $r:literal, $c:literal, $n:literal, $edges:expr, $measure:expr, $stiffness:path, $ks:literal, $mass:path, $km:literal) => {
        impl Shape<$r, $n> for $family {
            const REFERENCE_MEASURE: f64 = $measure;

            type StiffnessRule<S: Scalar> = [QuadraturePoint<S, $r>; $ks];
            type MassRule<S: Scalar> = [QuadraturePoint<S, $r>; $km];

            fn stiffness_rule<S: Scalar>() -> Self::StiffnessRule<S> {
                $stiffness()
            }

            fn mass_rule<S: Scalar>() -> Self::MassRule<S> {
                $mass()
            }

            fn nodes<S: Scalar>() -> [[S; $r]; $n] {
                quadratic_nodes::<S, $r, $c, $n>(&$edges)
            }

            fn centroid<S: Scalar>() -> [S; $r] {
                simplex_centroid()
            }

            fn values<S: Scalar>(xi: [S; $r]) -> [S; $n] {
                quadratic_values::<S, $r, $c, $n>(xi, &$edges)
            }

            fn derivatives<S: Scalar>(xi: [S; $r]) -> [[S; $r]; $n] {
                quadratic_derivatives::<S, $r, $c, $n>(xi, &$edges)
            }
        }
    };
}

linear_simplex!(Line2, 1, 2, 1.0, line::degree1, 1, line::degree3, 2);
linear_simplex!(Tri3, 2, 3, 0.5, triangle::degree1, 1, triangle::degree2, 3);
linear_simplex!(
    Tet4,
    3,
    4,
    1.0 / 6.0,
    tetrahedron::degree1,
    1,
    tetrahedron::degree2,
    4
);
quadratic_simplex!(
    Line3,
    1,
    2,
    3,
    LINE_EDGES,
    1.0,
    line::degree3,
    2,
    line::degree5,
    3
);
quadratic_simplex!(
    Tri6,
    2,
    3,
    6,
    TRIANGLE_EDGES,
    0.5,
    triangle::degree2,
    3,
    triangle::degree4,
    6
);
quadratic_simplex!(
    Tet10,
    3,
    4,
    10,
    TETRAHEDRON_EDGES,
    1.0 / 6.0,
    tetrahedron::degree2,
    4,
    tetrahedron::degree5,
    14
);

/// Returns the corners of the reference simplex with `C = R + 1` vertices: the origin and
/// the unit point of each axis.
fn corners<S: Scalar, const R: usize, const C: usize>() -> [[S; R]; C] {
    core::array::from_fn(|corner| {
        core::array::from_fn(|axis| if corner == axis + 1 { S::ONE } else { S::ZERO })
    })
}

/// Returns the centroid of the reference simplex of dimension `R`: `1 / (R + 1)` along
/// every axis.
fn simplex_centroid<S: Scalar, const R: usize>() -> [S; R] {
    let mut vertices = S::ONE;

    for _ in 0..R {
        vertices += S::ONE;
    }

    [S::ONE / vertices; R]
}

/// Returns the derivatives of the barycentric coordinates with respect to `xi`: `-1` along
/// every axis for the first, the unit vectors for the others.
fn barycentric_derivatives<S: Scalar, const R: usize, const C: usize>() -> [[S; R]; C] {
    core::array::from_fn(|corner| {
        core::array::from_fn(|axis| {
            if corner == 0 {
                -S::ONE
            } else if corner == axis + 1 {
                S::ONE
            } else {
                S::ZERO
            }
        })
    })
}

/// Returns the corners followed by the edge midpoints of a quadratic simplex family.
fn quadratic_nodes<S: Scalar, const R: usize, const C: usize, const N: usize>(
    edges: &[[usize; 2]],
) -> [[S; R]; N] {
    let corners = corners::<S, R, C>();
    let half = S::from_f64(0.5);

    core::array::from_fn(|node| {
        if node < C {
            return corners[node];
        }

        let [a, b] = edges[node - C];

        core::array::from_fn(|axis| half * (corners[a][axis] + corners[b][axis]))
    })
}

/// Evaluates a quadratic simplex family: `L_k (2 L_k - 1)` at the corners and
/// `4 L_a L_b` on the edges.
fn quadratic_values<S: Scalar, const R: usize, const C: usize, const N: usize>(
    xi: [S; R],
    edges: &[[usize; 2]],
) -> [S; N] {
    let barycentric: [S; C] = shape_functions(xi);
    let two = S::from_f64(2.0);
    let four = S::from_f64(4.0);

    core::array::from_fn(|node| {
        if node < C {
            let l = barycentric[node];
            return l * (two * l - S::ONE);
        }

        let [a, b] = edges[node - C];

        four * barycentric[a] * barycentric[b]
    })
}

/// Differentiates a quadratic simplex family: `(4 L_k - 1) dL_k` at the corners and
/// `4 (L_b dL_a + L_a dL_b)` on the edges.
fn quadratic_derivatives<S: Scalar, const R: usize, const C: usize, const N: usize>(
    xi: [S; R],
    edges: &[[usize; 2]],
) -> [[S; R]; N] {
    let barycentric: [S; C] = shape_functions(xi);
    let slopes = barycentric_derivatives::<S, R, C>();
    let four = S::from_f64(4.0);

    core::array::from_fn(|node| {
        if node < C {
            let factor = four * barycentric[node] - S::ONE;
            return slopes[node].map(|slope| factor * slope);
        }

        let [a, b] = edges[node - C];

        core::array::from_fn(|axis| {
            four * (barycentric[b] * slopes[a][axis] + barycentric[a] * slopes[b][axis])
        })
    })
}
