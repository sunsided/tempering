//! Volume cells whose geometry is interpolated with their own shape functions.

use core::marker::PhantomData;

use super::integration::{Element, ElementNodes, Evaluation, Integrable};
use super::jacobian::{invert, jacobian};
use super::shape::{self, Shape};
use super::{Orientation, degeneracy_threshold};
use crate::{Error, Scalar};

/// A volume cell of the shape family `F` with `N` nodes in `D` dimensions.
///
/// Positions and fields are interpolated with the same shape functions, so a cell may be
/// distorted (a general quadrilateral) or curved (midside nodes off the straight edge).
/// Gradients and the measure density vary over the cell and are evaluated per quadrature
/// point through [`Element::evaluate`].
///
/// Use the aliases: [`Line2`], [`Line3`], [`Quad4`], [`Quad8`], [`Tri6`], [`Hex8`] and
/// [`Tet10`]. Linear triangles and tetrahedra have the dedicated affine types
/// [`Tri3`](super::Tri3) and [`Tet4`](super::Tet4); `Isoparametric<S, shape::Tri3, 2, 3>`
/// computes the same values the slow way and exists for cross-checks.
///
/// # Validity
///
/// [`new`](Self::new) requires every coordinate to be finite and the Jacobian determinant
/// to be clearly away from zero, with one sign, at every node and at the centroid. That
/// rejects collapsed and folded cells. It cannot prove the sign is the same everywhere for
/// strongly distorted quadratic cells; [`Element::evaluate`] reports
/// [`Error::InvertedElement`] at any point where it is not.
///
/// # Examples
///
/// ```
/// use femto_core::element::{Element, Quad4};
///
/// // A parallelogram with area 2.
/// let cell = Quad4::new([[0.0_f64, 0.0], [2.0, 0.0], [2.5, 1.0], [0.5, 1.0]])?;
///
/// assert!((cell.volume()? - 2.0).abs() < 1e-14);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, PartialEq)]
pub struct Isoparametric<S, F, const D: usize, const N: usize> {
    /// Node coordinates in the node order of the family.
    nodes: [[S; D]; N],
    /// Sign of the Jacobian determinant at the centroid.
    orientation: Orientation,
    /// Smallest admissible absolute Jacobian determinant, relative to the cell size.
    threshold: S,
    /// The shape family; carries no data.
    family: PhantomData<F>,
}

impl<S: Copy, F, const D: usize, const N: usize> Clone for Isoparametric<S, F, D, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Copy, F, const D: usize, const N: usize> Copy for Isoparametric<S, F, D, N> {}

/// The two-node line in one dimension, for bars and 1D diffusion.
pub type Line2<S> = Isoparametric<S, shape::Line2, 1, 2>;
/// The three-node quadratic line in one dimension.
pub type Line3<S> = Isoparametric<S, shape::Line3, 1, 3>;
/// The four-node bilinear quadrilateral.
pub type Quad4<S> = Isoparametric<S, shape::Quad4, 2, 4>;
/// The eight-node serendipity quadrilateral.
pub type Quad8<S> = Isoparametric<S, shape::Quad8, 2, 8>;
/// The six-node quadratic triangle.
pub type Tri6<S> = Isoparametric<S, shape::Tri6, 2, 6>;
/// The eight-node trilinear hexahedron.
pub type Hex8<S> = Isoparametric<S, shape::Hex8, 3, 8>;
/// The ten-node quadratic tetrahedron.
pub type Tet10<S> = Isoparametric<S, shape::Tet10, 3, 10>;

impl<S: Scalar, F: Shape<D, N>, const D: usize, const N: usize> Isoparametric<S, F, D, N> {
    /// Builds the cell from its node coordinates.
    ///
    /// Both orientations are accepted, as for the affine cells; see
    /// [`element`](super).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if a coordinate is not finite, or if the
    /// Jacobian determinant at a node or the centroid is not larger in magnitude than
    /// `16 * EPSILON * h^D` (with `h` the largest node distance) or has a different sign
    /// than at the centroid.
    pub fn new(nodes: [[S; D]; N]) -> Result<Self, Error> {
        let threshold = degeneracy_threshold(&nodes, D);
        let centroid = determinant::<S, F, D, N>(&nodes, F::centroid());

        if !(threshold.is_finite() && centroid.is_finite() && centroid.abs() > threshold) {
            return Err(Error::DegenerateElement);
        }

        let positive = centroid > S::ZERO;
        let consistent = F::nodes::<S>().into_iter().all(|xi| {
            let value = determinant::<S, F, D, N>(&nodes, xi);
            value.is_finite() && value.abs() > threshold && (value > S::ZERO) == positive
        });

        if !consistent {
            return Err(Error::DegenerateElement);
        }

        Ok(Self {
            nodes,
            orientation: if positive {
                Orientation::Positive
            } else {
                Orientation::Negative
            },
            threshold,
            family: PhantomData,
        })
    }

    /// Returns `true` if a Jacobian determinant is admissible for this cell: finite, of the
    /// cell's sign and larger in magnitude than the degeneracy threshold.
    fn admits(&self, determinant: S) -> bool {
        let signed = match self.orientation {
            Orientation::Positive => determinant,
            Orientation::Negative => -determinant,
        };

        determinant.is_finite() && signed > self.threshold
    }
}

/// Returns the Jacobian determinant of the reference map of `nodes` at `xi`.
fn determinant<S: Scalar, F: Shape<D, N>, const D: usize, const N: usize>(
    nodes: &[[S; D]; N],
    xi: [S; D],
) -> S {
    invert(&jacobian(nodes, &F::derivatives(xi))).0
}

impl<S, F, const D: usize, const N: usize> Integrable<S, D, D, N> for Isoparametric<S, F, D, N>
where
    S: Scalar,
    F: Shape<D, N>,
{
    fn nodes(&self) -> &[[S; D]; N] {
        &self.nodes
    }

    fn shape(&self, xi: [S; D]) -> [S; N] {
        F::values(xi)
    }

    fn density(&self, xi: [S; D]) -> Result<S, Error> {
        let determinant = determinant::<S, F, D, N>(&self.nodes, xi);

        if !self.admits(determinant) {
            return Err(Error::InvertedElement);
        }

        Ok(determinant.abs() * S::from_f64(F::REFERENCE_MEASURE))
    }
}

impl<S, F, const D: usize, const N: usize> Element<S, D, N> for Isoparametric<S, F, D, N>
where
    S: Scalar,
    F: Shape<D, N>,
{
    type StiffnessRule = F::StiffnessRule<S>;
    type MassRule = F::MassRule<S>;

    fn stiffness_rule() -> Self::StiffnessRule {
        F::stiffness_rule()
    }

    fn mass_rule() -> Self::MassRule {
        F::mass_rule()
    }

    fn orientation(&self) -> Orientation {
        self.orientation
    }

    fn evaluate(&self, xi: [S; D]) -> Result<Evaluation<S, D, N>, Error> {
        let derivatives = F::derivatives(xi);
        let (determinant, inverse) = invert(&jacobian(&self.nodes, &derivatives));

        if !self.admits(determinant) {
            return Err(Error::InvertedElement);
        }

        let gradients = derivatives.map(|slopes| {
            core::array::from_fn(|i| {
                slopes
                    .iter()
                    .zip(&inverse)
                    .fold(S::ZERO, |sum, (&slope, row)| sum + slope * row[i])
            })
        });

        Ok(Evaluation {
            shape: F::values(xi),
            gradients,
            density: determinant.abs() * S::from_f64(F::REFERENCE_MEASURE),
        })
    }
}

/// Implements [`ElementNodes`] for the node array of an isoparametric family.
macro_rules! isoparametric_nodes {
    ($alias:ident, $d:literal, $n:literal) => {
        impl<S: Scalar> ElementNodes<S, $d, $n> for [[S; $d]; $n] {
            type Element = $alias<S>;

            fn into_element(self) -> Result<$alias<S>, Error> {
                $alias::new(self)
            }
        }
    };
}

isoparametric_nodes!(Line2, 1, 2);
isoparametric_nodes!(Line3, 1, 3);
isoparametric_nodes!(Quad4, 2, 4);
isoparametric_nodes!(Quad8, 2, 8);
isoparametric_nodes!(Tri6, 2, 6);
isoparametric_nodes!(Hex8, 3, 8);
isoparametric_nodes!(Tet10, 3, 10);

#[cfg(test)]
mod tests {
    use super::{Hex8, Isoparametric, Line2, Quad4, Quad8, Tet10, Tri6};
    use crate::Error;
    use crate::element::shape::{self, Shape};
    use crate::element::{Element, LinearSimplex, Orientation, Tri3};
    use crate::testing::{assert_all_close, assert_close};

    /// A convex but irregular quadrilateral, counter-clockwise.
    const QUAD: [[f64; 2]; 4] = [[0.0, 0.0], [2.0, -0.25], [2.5, 1.5], [-0.25, 1.0]];

    /// Evaluates the linear field `1 + 2x - 3y + 0.5z` on the first `D` coordinates.
    fn linear_field<const D: usize>(point: &[f64; D]) -> f64 {
        let slopes = [2.0, -3.0, 0.5];

        1.0 + point.iter().zip(slopes).map(|(x, s)| x * s).sum::<f64>()
    }

    /// Asserts that interpolating a linear field gives its exact gradient at every point of
    /// the stiffness rule.
    fn assert_linear_gradient_is_exact<E: Element<f64, D, N>, const D: usize, const N: usize>(
        element: &E,
    ) {
        let values = element.nodes().map(|node| linear_field(&node));

        for point in E::stiffness_rule().as_ref() {
            let evaluation = element.evaluate(point.position).unwrap();
            let gradient = evaluation.scalar_gradient(&values);

            assert_all_close(&gradient, &[2.0, -3.0, 0.5][..D], 1e-12);
            assert_close(
                evaluation.interpolate(&values),
                linear_field(&element.position(point.position)),
                1e-12,
            );
        }
    }

    /// Returns the nodes of the family `F` mapped by `x -> A x + b` for a fixed affine map.
    fn affine_image<F: Shape<D, N>, const D: usize, const N: usize>() -> [[f64; D]; N] {
        let matrix = [[1.5, 0.25, 0.0], [-0.5, 1.0, 0.25], [0.125, 0.0, 2.0]];

        F::nodes::<f64>().map(|xi| {
            core::array::from_fn(|i| 0.3 + (0..D).map(|j| matrix[i][j] * xi[j]).sum::<f64>())
        })
    }

    /// The area of a quadrilateral is the shoelace area, for both orientations.
    #[test]
    fn quadrilateral_area_matches_the_shoelace_formula() {
        let shoelace = 0.5
            * (0..4)
                .map(|k| {
                    let (a, b) = (QUAD[k], QUAD[(k + 1) % 4]);
                    a[0] * b[1] - b[0] * a[1]
                })
                .sum::<f64>();
        let cell = Quad4::new(QUAD).unwrap();
        let mirrored = Quad4::new([QUAD[0], QUAD[3], QUAD[2], QUAD[1]]).unwrap();

        assert_close(cell.volume().unwrap(), shoelace, 1e-14);
        assert_close(mirrored.volume().unwrap(), shoelace, 1e-14);
        assert_eq!(cell.orientation(), Orientation::Positive);
        assert_eq!(mirrored.orientation(), Orientation::Negative);
    }

    /// Every element reproduces linear fields exactly, even when distorted: the property
    /// behind the patch test.
    #[test]
    fn linear_fields_are_reproduced_on_distorted_cells() {
        let mut curved_triangle = affine_image::<shape::Tri6, 2, 6>();
        curved_triangle[4][0] += 0.05;
        let mut curved_tetrahedron = affine_image::<shape::Tet10, 3, 10>();
        curved_tetrahedron[9][2] -= 0.04;
        let mut warped_hexahedron = affine_image::<shape::Hex8, 3, 8>();
        warped_hexahedron[6] = [2.0, 1.2, 2.6];
        let mut curved_quadrilateral = affine_image::<shape::Quad8, 2, 8>();
        curved_quadrilateral[5][0] += 0.1;

        assert_linear_gradient_is_exact(&Quad4::new(QUAD).unwrap());
        assert_linear_gradient_is_exact(&Tri6::new(curved_triangle).unwrap());
        assert_linear_gradient_is_exact(&Tet10::new(curved_tetrahedron).unwrap());
        assert_linear_gradient_is_exact(&Hex8::new(warped_hexahedron).unwrap());
        assert_linear_gradient_is_exact(&Quad8::new(curved_quadrilateral).unwrap());
        assert_linear_gradient_is_exact(&Line2::new([[0.5], [2.0]]).unwrap());
    }

    /// The isoparametric linear triangle agrees with the affine one.
    #[test]
    fn isoparametric_triangle_matches_the_affine_one() {
        let vertices = [[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]];
        let affine = Tri3::new(vertices).unwrap();
        let generic = Isoparametric::<f64, shape::Tri3, 2, 3>::new(vertices).unwrap();
        let evaluation = generic.evaluate([0.2, 0.3]).unwrap();

        assert_close(
            evaluation.density,
            crate::element::AffineCell::measure(&affine),
            1e-14,
        );

        for (actual, expected) in evaluation.gradients.iter().zip(affine.gradients()) {
            assert_all_close(actual, expected, 1e-14);
        }
    }

    /// The volume of an affine image of the reference cube is `|det A| * 8`.
    #[test]
    fn affine_hexahedron_volume_is_exact() {
        let cell = Hex8::new(affine_image::<shape::Hex8, 3, 8>()).unwrap();
        let determinant = 1.5 * (1.0 * 2.0 - 0.0) - 0.25 * (-0.5 * 2.0 - 0.25 * 0.125);

        assert_close(cell.volume().unwrap(), 8.0 * determinant, 1e-13);
    }

    /// Collapsed, folded (bow-tie) and non-finite cells are rejected.
    #[test]
    fn invalid_cells_are_rejected() {
        let collapsed = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
        let bow_tie = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let not_finite = [[0.0, 0.0], [1.0, 0.0], [1.0, f64::NAN], [0.0, 1.0]];

        for nodes in [collapsed, bow_tie, not_finite] {
            assert_eq!(Quad4::new(nodes), Err(Error::DegenerateElement));
        }
    }

    /// A non-convex quadrilateral passes the node checks only if its determinant keeps its
    /// sign there; one with a reflex corner fails them.
    #[test]
    fn reflex_corner_is_rejected() {
        let dart = [[0.0, 0.0], [2.0, 0.0], [0.4, 0.4], [0.0, 2.0]];

        assert_eq!(Quad4::new(dart), Err(Error::DegenerateElement));
    }

    /// A midside node pulled across its edge folds the cell, which `evaluate` reports.
    #[test]
    fn folded_quadratic_cells_report_inversion_or_are_rejected() {
        let mut nodes = affine_image::<shape::Tri6, 2, 6>();
        let centroid: [f64; 2] =
            core::array::from_fn(|axis| nodes[..3].iter().map(|n| n[axis]).sum::<f64>() / 3.0);
        nodes[3] = core::array::from_fn(|axis| 2.2 * centroid[axis] - 1.2 * nodes[3][axis]);

        match Tri6::new(nodes) {
            Err(error) => assert_eq!(error, Error::DegenerateElement),
            Ok(cell) => {
                let any_inverted = (0..=10).any(|step| {
                    let t = f64::from(step) / 10.0;
                    cell.evaluate([t, 0.0]).is_err()
                });

                assert!(any_inverted);
            }
        }
    }

    /// A determinant is admitted only if it is finite, has the cell's sign and is strictly
    /// larger in magnitude than the threshold.
    #[test]
    fn admitted_determinants_are_finite_signed_and_beyond_the_threshold() {
        let cell = Quad4::new(QUAD).unwrap();
        let mirrored = Quad4::new([QUAD[0], QUAD[3], QUAD[2], QUAD[1]]).unwrap();

        assert!(cell.admits(1.0));
        assert!(mirrored.admits(-1.0));
        assert!(!cell.admits(-1.0));
        assert!(!cell.admits(cell.threshold));
        assert!(!cell.admits(f64::INFINITY));
        assert!(!cell.admits(f64::NAN));
    }
}
