//! The contracts quadrature-based kernels integrate against.
//!
//! [`Integrable`] is anything a quadrature rule can run over: shape function values and a
//! measure density at every reference point. Volume cells add shape gradients through
//! [`Element`]. [`ElementNodes`] picks the element type that a node array of a given size
//! describes, so mesh-level code can stay generic over the element.
//!
//! ```mermaid
//! flowchart LR
//!     I[Integrable: values, density] --> L[load kernels]
//!     I --> E[Element: + gradients, rules]
//!     E --> K[stiffness, mass, internal force]
//!     N[ElementNodes] --> E
//! ```

use super::Orientation;
use crate::quadrature::QuadraturePoint;
use crate::{Error, Scalar};

/// A cell with `N` nodes in `D` dimensions over a reference domain of dimension `R`, that a
/// quadrature rule can integrate over.
///
/// Implemented by the volume cells ([`Element`]s, with `R = D`) and by the boundary cells
/// ([`Edge2`](super::Edge2), [`Face3`](super::Face3) and the [`Facet`](super::Facet)s,
/// with `R = D - 1`).
pub trait Integrable<S: Scalar, const D: usize, const R: usize, const N: usize> {
    /// The node coordinates in node order.
    fn nodes(&self) -> &[[S; D]; N];

    /// Evaluates the shape functions at the reference point `xi`.
    fn shape(&self, xi: [S; R]) -> [S; N];

    /// Returns the measure density at `xi`: the factor that turns a normalized quadrature
    /// weight into a length, area or volume, `|det J| * REFERENCE_MEASURE`.
    ///
    /// On an affine cell it is the cell's measure everywhere.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the map is singular or folds over at `xi`.
    fn density(&self, xi: [S; R]) -> Result<S, Error>;

    /// Maps reference coordinates to a point in space.
    fn position(&self, xi: [S; R]) -> [S; D] {
        let weights = self.shape(xi);
        let mut point = [S::ZERO; D];

        for (node, weight) in self.nodes().iter().zip(weights) {
            for (coordinate, &component) in point.iter_mut().zip(node) {
                *coordinate += weight * component;
            }
        }

        point
    }

    /// Integrates `integrand(xi)` over the cell with `rule`.
    ///
    /// # Errors
    ///
    /// Returns the first error of [`density`](Self::density).
    fn integrate(
        &self,
        rule: &[QuadraturePoint<S, R>],
        mut integrand: impl FnMut([S; R]) -> S,
    ) -> Result<S, Error> {
        let mut total = S::ZERO;

        for point in rule {
            total += point.weight * self.density(point.position)? * integrand(point.position);
        }

        Ok(total)
    }
}

/// Everything a kernel needs at one quadrature point of a volume cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation<S, const D: usize, const N: usize> {
    /// Shape function values. They sum to one.
    pub shape: [S; N],
    /// Spatial gradient of each shape function. They sum to zero.
    pub gradients: [[S; D]; N],
    /// Measure density, `|det J| * REFERENCE_MEASURE`. Always positive.
    pub density: S,
}

impl<S: Scalar, const D: usize, const N: usize> Evaluation<S, D, N> {
    /// Returns the value of the field that interpolates one value per node.
    #[must_use]
    pub fn interpolate(&self, values: &[S; N]) -> S {
        self.shape
            .iter()
            .zip(values)
            .fold(S::ZERO, |sum, (&weight, &value)| sum + weight * value)
    }

    /// Returns the gradient of the field that interpolates one value per node.
    #[must_use]
    pub fn scalar_gradient(&self, values: &[S; N]) -> [S; D] {
        let mut gradient = [S::ZERO; D];

        for (shape_gradient, &value) in self.gradients.iter().zip(values) {
            for (component, &slope) in gradient.iter_mut().zip(shape_gradient) {
                *component += value * slope;
            }
        }

        gradient
    }

    /// Returns the gradient of the field that interpolates one vector per node. Entry
    /// `[i][j]` is the derivative of component `i` along axis `j`.
    #[must_use]
    pub fn vector_gradient(&self, values: &[[S; D]; N]) -> [[S; D]; D] {
        let mut gradient = [[S::ZERO; D]; D];

        for (shape_gradient, value) in self.gradients.iter().zip(values) {
            for (row, &component) in gradient.iter_mut().zip(value) {
                for (entry, &slope) in row.iter_mut().zip(shape_gradient) {
                    *entry += component * slope;
                }
            }
        }

        gradient
    }
}

/// A volume cell: an [`Integrable`] whose reference dimension equals the space dimension,
/// with shape gradients and the quadrature rules that suit it.
pub trait Element<S: Scalar, const D: usize, const N: usize>: Integrable<S, D, D, N> {
    /// The rule [`stiffness_rule`](Self::stiffness_rule) returns.
    type StiffnessRule: AsRef<[QuadraturePoint<S, D>]>;
    /// The rule [`mass_rule`](Self::mass_rule) returns.
    type MassRule: AsRef<[QuadraturePoint<S, D>]>;

    /// The rule that integrates stiffness terms (products of two shape gradients) exactly
    /// on an undistorted cell.
    #[must_use]
    fn stiffness_rule() -> Self::StiffnessRule;

    /// The rule that integrates mass terms (products of two shape functions) exactly on
    /// an undistorted cell.
    #[must_use]
    fn mass_rule() -> Self::MassRule;

    /// The handedness of the node order, the sign of `det J` throughout the cell.
    fn orientation(&self) -> Orientation;

    /// Evaluates shape functions, their spatial gradients and the measure density at the
    /// reference point `xi`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the map is singular at `xi` or its Jacobian
    /// determinant has the opposite sign of the cell's [orientation](Self::orientation).
    fn evaluate(&self, xi: [S; D]) -> Result<Evaluation<S, D, N>, Error>;

    /// Returns the length, area or volume of the cell, integrated with the
    /// [mass rule](Self::mass_rule). Exact for every cell whose density is a polynomial
    /// the rule integrates, which includes every undistorted cell.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the map folds over at a quadrature point.
    fn volume(&self) -> Result<S, Error> {
        self.integrate(Self::mass_rule().as_ref(), |_| S::ONE)
    }
}

/// Node coordinates that determine a volume cell.
///
/// Implemented for `[[S; D]; N]` with every `(D, N)` pair this crate has an element for:
///
/// | `D` | `N` | Element |
/// |---|---|---|
/// | 1 | 2 | [`Line2`](super::Line2) |
/// | 1 | 3 | [`Line3`](super::Line3) |
/// | 2 | 3 | [`Tri3`](super::Tri3) |
/// | 2 | 4 | [`Quad4`](super::Quad4) |
/// | 2 | 6 | [`Tri6`](super::Tri6) |
/// | 2 | 8 | [`Quad8`](super::Quad8) |
/// | 3 | 4 | [`Tet4`](super::Tet4) |
/// | 3 | 8 | [`Hex8`](super::Hex8) |
/// | 3 | 10 | [`Tet10`](super::Tet10) |
///
/// It lets mesh-level code, such as the assembly and matrix-free operators of
/// `femto::solve`, work with any of them through the node count alone.
pub trait ElementNodes<S: Scalar, const D: usize, const N: usize> {
    /// The element these nodes describe.
    type Element: Element<S, D, N>;

    /// Builds the element.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the nodes span no volume, fold the cell
    /// over, or a coordinate is not finite.
    fn into_element(self) -> Result<Self::Element, Error>;
}
