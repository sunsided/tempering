//! Cells: affine simplices with closed-form geometry, and isoparametric elements.
//!
//! | Cell | Space | Nodes | Role |
//! |---|---|---|---|
//! | [`Tri3`] | 2D | 3 | linear triangle, affine |
//! | [`Tet4`] | 3D | 4 | linear tetrahedron, affine |
//! | [`Line2`], [`Line3`] | 1D | 2, 3 | bar or 1D diffusion element |
//! | [`Quad4`] | 2D | 4 | bilinear quadrilateral |
//! | [`Tri6`] | 2D | 6 | quadratic triangle |
//! | [`Quad8`] | 2D | 8 | serendipity quadrilateral |
//! | [`Hex8`] | 3D | 8 | trilinear hexahedron |
//! | [`Tet10`] | 3D | 10 | quadratic tetrahedron |
//! | [`Edge2`] | 2D | 2 | boundary of a [`Tri3`] or [`Quad4`] mesh |
//! | [`Face3`] | 3D | 3 | boundary of a [`Tet4`] mesh |
//! | [`Edge3`] | 2D | 3 | boundary of a [`Tri6`] or [`Quad8`] mesh |
//! | [`Face4`] | 3D | 4 | boundary of a [`Hex8`] mesh |
//! | [`Face6`] | 3D | 6 | boundary of a [`Tet10`] mesh |
//!
//! A cell is built from its node coordinates, validated once, and then answers questions
//! about its geometry. It does not know the mesh it came from: callers keep nodes and
//! connectivity in whatever storage they like and construct cells on the fly.
//!
//! # Two kinds of cells
//!
//! The affine simplices [`Tri3`] and [`Tet4`] have constant shape gradients, cached at
//! construction, and implement [`LinearSimplex`]; the closed-form kernels of
//! [`kernel`](crate::kernel) use them without quadrature. Every volume cell, affine or
//! not, implements [`Element`]: shape values, gradients and the measure density per
//! reference point, plus the quadrature rules that suit it. The quadrature-based kernels
//! of [`kernel::integrated`](crate::kernel::integrated) work with any [`Element`], and
//! [`ElementNodes`] maps a node array to its element type for mesh-level code. The shape
//! functions themselves live in [`shape`].
//!
//! # Reference coordinates and shape functions
//!
//! A cell with `N` nodes has the reference dimension `R = N - 1`. With reference coordinates
//! `xi`, the shape function of the first node is `1 - sum(xi)` and the shape function of node
//! `i + 1` is `xi[i]`. See [`shape_functions`].
//!
//! # Orientation
//!
//! [`Tri3`] and [`Tet4`] accept both vertex orders. A cell is [`Orientation::Positive`] if
//! its vertices are counter-clockwise (triangle) or if the last three vertices appear
//! counter-clockwise seen from outside, opposite the first (tetrahedron); that is the case
//! when the Jacobian determinant of the reference map is positive. Measures are always
//! positive and shape gradients do not depend on the vertex order, so the linear kernels of
//! this crate give the same result for either orientation. Code that cares, such as a
//! deformation gradient that must detect inversion, reads [`LinearSimplex::orientation`].
//!
//! # Degenerate cells
//!
//! Construction fails with [`Error::DegenerateElement`] if any coordinate is not finite, if
//! the cell's measure is not larger than `16 * EPSILON * h^R`, where `h` is its longest edge
//! and `R` its reference dimension, or if the reciprocal of the measure overflows. The last
//! condition only bites for cells so small that their measure is close to the smallest
//! positive number of the scalar type, such as an `f32` triangle with sides of `1e-20`:
//! their shape is fine, but the gradients, which divide by the measure, would be infinite. A
//! cell that passes has shape gradients that are finite and meaningful in the precision of
//! its scalar type.

mod affine;
mod edge2;
mod face3;
mod facet;
mod integration;
mod isoparametric;
mod jacobian;
pub mod shape;
mod tet4;
mod tri3;

pub use edge2::Edge2;
pub use face3::Face3;
pub use facet::{Edge3, Face4, Face6, Facet};
pub use integration::{Element, ElementNodes, Evaluation, Integrable};
pub use isoparametric::{Hex8, Isoparametric, Line2, Line3, Quad4, Quad8, Tet10, Tri6};
pub use tet4::Tet4;
pub use tri3::Tri3;

use crate::vector::longest_edge_squared;
use crate::{Error, Scalar};

/// The handedness of a cell's vertex order. See the [module documentation](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Orientation {
    /// The Jacobian determinant of the reference map is positive.
    Positive,
    /// The Jacobian determinant of the reference map is negative: the cell is mirrored.
    Negative,
}

/// A straight-sided simplex with `N` nodes and reference dimension `R`, embedded in `D`
/// dimensions.
///
/// `N` is always `R + 1`. Volume cells have `R = D`, boundary cells `R = D - 1`.
pub trait AffineCell<S: Scalar, const D: usize, const R: usize, const N: usize> {
    /// The vertex coordinates the cell was built from, in node order.
    fn vertices(&self) -> &[[S; D]; N];

    /// The length, area or volume of the cell. Always positive.
    fn measure(&self) -> S;

    /// Maps reference coordinates to a point in space.
    fn map(&self, xi: [S; R]) -> [S; D] {
        let weights = shape_functions::<S, R, N>(xi);
        let mut point = [S::ZERO; D];

        for (vertex, weight) in self.vertices().iter().zip(weights) {
            for (coordinate, &component) in point.iter_mut().zip(vertex) {
                *coordinate += weight * component;
            }
        }

        point
    }
}

/// A volume cell with linear shape functions, whose gradients are constant over the cell.
pub trait LinearSimplex<S: Scalar, const D: usize, const N: usize>: AffineCell<S, D, D, N> {
    /// The spatial gradient of each node's shape function.
    ///
    /// The gradients sum to zero. Each has the unit of an inverse length.
    fn gradients(&self) -> &[[S; D]; N];

    /// The handedness of the vertex order.
    fn orientation(&self) -> Orientation;

    /// Returns the gradient of the field that interpolates one value per node.
    fn scalar_gradient(&self, values: &[S; N]) -> [S; D] {
        let mut gradient = [S::ZERO; D];

        for (shape_gradient, &value) in self.gradients().iter().zip(values) {
            for (component, &slope) in gradient.iter_mut().zip(shape_gradient) {
                *component += value * slope;
            }
        }

        gradient
    }

    /// Returns the gradient of the field that interpolates one vector per node.
    ///
    /// Entry `[i][j]` is the derivative of component `i` along axis `j`. For nodal
    /// displacements this is the displacement gradient; for nodal positions of a deformed
    /// cell it is the deformation gradient.
    fn vector_gradient(&self, values: &[[S; D]; N]) -> [[S; D]; D] {
        let mut gradient = [[S::ZERO; D]; D];

        for (shape_gradient, value) in self.gradients().iter().zip(values) {
            for (row, &component) in gradient.iter_mut().zip(value) {
                for (entry, &slope) in row.iter_mut().zip(shape_gradient) {
                    *entry += component * slope;
                }
            }
        }

        gradient
    }
}

/// Vertex coordinates that determine a volume cell.
///
/// Implemented for `[[S; 2]; 3]` (a [`Tri3`]) and `[[S; 3]; 4]` (a [`Tet4`]). It lets code
/// that is generic over the space dimension build the right cell from a vertex array
/// without naming the cell type.
pub trait SimplexVertices<S: Scalar, const D: usize, const N: usize> {
    /// The cell these vertices span.
    type Cell: LinearSimplex<S, D, N>;

    /// Builds the cell.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the vertices span no volume or a coordinate
    /// is not finite.
    fn into_cell(self) -> Result<Self::Cell, Error>;
}

impl<S: Scalar> SimplexVertices<S, 2, 3> for [[S; 2]; 3] {
    type Cell = Tri3<S>;

    fn into_cell(self) -> Result<Tri3<S>, Error> {
        Tri3::new(self)
    }
}

impl<S: Scalar> SimplexVertices<S, 3, 4> for [[S; 3]; 4] {
    type Cell = Tet4<S>;

    fn into_cell(self) -> Result<Tet4<S>, Error> {
        Tet4::new(self)
    }
}

/// Evaluates the `N` linear shape functions at the reference coordinates `xi`.
///
/// The values sum to one. They are the barycentric coordinates of the point, so all of them
/// lie in `[0, 1]` exactly when the point is inside the cell.
///
/// `N` must be `R + 1`; anything else fails to compile.
#[must_use]
pub fn shape_functions<S: Scalar, const R: usize, const N: usize>(xi: [S; R]) -> [S; N] {
    const { assert!(N == R + 1, "a simplex of dimension R has R + 1 nodes") };

    let mut values = [S::ZERO; N];
    let mut first = S::ONE;

    for (value, coordinate) in values[1..].iter_mut().zip(xi) {
        *value = coordinate;
        first -= coordinate;
    }

    values[0] = first;

    values
}

/// Checks that a cell with the given `measure` is usable.
///
/// `reference_dimension` is the `R` of the cell. See the [module documentation](self) for
/// the criterion.
///
/// # Errors
///
/// Returns [`Error::DegenerateElement`] if the measure is NaN, infinite, not larger than
/// `16 * EPSILON * h^R` with `h` the longest edge between `vertices`, or so small that its
/// reciprocal overflows.
fn ensure_not_degenerate<S: Scalar, const D: usize, const N: usize>(
    vertices: &[[S; D]; N],
    measure: S,
    reference_dimension: usize,
) -> Result<(), Error> {
    let threshold = degeneracy_threshold(vertices, reference_dimension);

    let invertible = (S::ONE / measure).is_finite();

    if measure.is_finite() && threshold.is_finite() && measure > threshold && invertible {
        return Ok(());
    }

    Err(Error::DegenerateElement)
}

/// Returns `16 * EPSILON * h^R`, the smallest measure (or Jacobian determinant) a cell with
/// the given nodes may have, with `h` the largest distance between two nodes and `R` the
/// reference dimension.
///
/// The result is NaN or infinite if a coordinate is; callers treat that as degenerate.
fn degeneracy_threshold<S: Scalar, const D: usize, const N: usize>(
    nodes: &[[S; D]; N],
    reference_dimension: usize,
) -> S {
    let longest_edge = longest_edge_squared(nodes).sqrt();
    let mut threshold = S::from_f64(16.0) * S::EPSILON;

    for _ in 0..reference_dimension {
        threshold *= longest_edge;
    }

    let finite = nodes
        .iter()
        .flatten()
        .all(|coordinate| coordinate.is_finite());

    if finite {
        threshold
    } else {
        S::from_f64(f64::NAN)
    }
}

#[cfg(test)]
mod tests {
    use super::shape_functions;
    use crate::testing::assert_all_close;

    /// The shape functions are the barycentric coordinates of the reference point.
    #[test]
    fn shape_functions_are_barycentric_coordinates() {
        let line: [f64; 2] = shape_functions([0.25]);
        let triangle: [f64; 3] = shape_functions([0.25, 0.5]);
        let tetrahedron: [f64; 4] = shape_functions([0.125, 0.25, 0.5]);

        assert_all_close(&line, &[0.75, 0.25], 0.0);
        assert_all_close(&triangle, &[0.25, 0.25, 0.5], 0.0);
        assert_all_close(&tetrahedron, &[0.125, 0.125, 0.25, 0.5], 0.0);
    }

    /// The shape functions sum to one everywhere, including outside the cell.
    #[test]
    fn shape_functions_form_a_partition_of_unity() {
        for xi in [[0.0, 0.0, 0.0], [0.3, 0.1, 0.2], [1.5, -0.5, 2.0]] {
            let values: [f64; 4] = shape_functions(xi);

            assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
    }
}
