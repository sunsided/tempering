//! Curved and quadrilateral boundary cells of the isoparametric families.

use core::marker::PhantomData;

use super::degeneracy_threshold;
use super::integration::Integrable;
use super::jacobian::{gram_density, jacobian};
use super::shape::{self, Shape};
use crate::{Error, Scalar};

/// A boundary cell of the shape family `F`: a curve (`R = 1`) or surface (`R = 2`) with
/// `N` nodes embedded in `D = R + 1` dimensions.
///
/// It integrates boundary terms, prescribed fluxes and tractions, over a side of an
/// isoparametric volume cell. Use the aliases [`Edge3`], [`Face4`] and [`Face6`]; the
/// straight [`Edge2`](super::Edge2) and flat [`Face3`](super::Face3) serve the linear
/// cells.
///
/// | Volume cell | Side |
/// |---|---|
/// | [`Quad4`](super::Quad4) | [`Edge2`](super::Edge2) |
/// | [`Tri6`](super::Tri6), [`Quad8`](super::Quad8) | [`Edge3`] |
/// | [`Hex8`](super::Hex8) | [`Face4`] |
/// | [`Tet10`](super::Tet10) | [`Face6`] |
///
/// # Examples
///
/// ```
/// use femto_core::element::{Edge3, Integrable};
///
/// // A quarter of the unit circle, approximated by a parabola through three points.
/// let half = core::f64::consts::FRAC_1_SQRT_2;
/// let arc = Edge3::new([[1.0, 0.0], [0.0, 1.0], [half, half]])?;
/// let length = arc.integrate(&Edge3::<f64>::rule(), |_| 1.0)?;
///
/// // The parabola is about half a percent shorter than the arc.
/// assert!((length - core::f64::consts::FRAC_PI_2).abs() < 1e-2);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, PartialEq)]
pub struct Facet<S, F, const D: usize, const R: usize, const N: usize> {
    /// Node coordinates in the node order of the family.
    nodes: [[S; D]; N],
    /// Smallest admissible measure density, relative to the facet size.
    threshold: S,
    /// The shape family; carries no data.
    family: PhantomData<F>,
}

impl<S: Copy, F, const D: usize, const R: usize, const N: usize> Clone for Facet<S, F, D, R, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Copy, F, const D: usize, const R: usize, const N: usize> Copy for Facet<S, F, D, R, N> {}

/// The three-node quadratic edge of a [`Tri6`](super::Tri6) or [`Quad8`](super::Quad8)
/// mesh: ends `0, 1`, midpoint `2`.
pub type Edge3<S> = Facet<S, shape::Line3, 2, 1, 3>;
/// The four-node bilinear face of a [`Hex8`](super::Hex8) mesh.
pub type Face4<S> = Facet<S, shape::Quad4, 3, 2, 4>;
/// The six-node quadratic face of a [`Tet10`](super::Tet10) mesh.
pub type Face6<S> = Facet<S, shape::Tri6, 3, 2, 6>;

impl<S, F, const D: usize, const R: usize, const N: usize> Facet<S, F, D, R, N>
where
    S: Scalar,
    F: Shape<R, N>,
{
    /// Builds the facet from its node coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if a coordinate is not finite or the measure
    /// density at a node or the centroid is not larger than `16 * EPSILON * h^R`, with `h`
    /// the largest node distance.
    pub fn new(nodes: [[S; D]; N]) -> Result<Self, Error> {
        let threshold = degeneracy_threshold(&nodes, R);
        let probes = F::nodes::<S>().into_iter().chain([F::centroid::<S>()]);
        let mut valid = threshold.is_finite();

        for xi in probes {
            let density = raw_density::<S, F, D, R, N>(&nodes, xi);
            valid &= density.is_finite() && density > threshold;
        }

        if !valid {
            return Err(Error::DegenerateElement);
        }

        Ok(Self {
            nodes,
            threshold,
            family: PhantomData,
        })
    }

    /// Returns the rule that integrates the products of two shape functions exactly on a
    /// straight or flat facet; it is the right rule for load vectors with smooth data.
    #[must_use]
    pub fn rule() -> F::MassRule<S> {
        F::mass_rule()
    }

    /// Returns the tangent vectors of the facet at `xi`: column `r` of the Jacobian, the
    /// derivative of the position along `xi[r]`.
    #[must_use]
    pub fn tangents(&self, xi: [S; R]) -> [[S; D]; R] {
        let jacobian = jacobian(&self.nodes, &F::derivatives(xi));

        core::array::from_fn(|r| core::array::from_fn(|i| jacobian[i][r]))
    }
}

impl<S: Scalar, F: Shape<1, 3>> Facet<S, F, 2, 1, 3> {
    /// Returns the unit normal to the right of the direction of travel at `xi`.
    ///
    /// For the boundary edges of a counter-clockwise domain, traversed counter-clockwise,
    /// this is the outward normal, as for [`Edge2::right_normal`](super::Edge2::right_normal).
    #[must_use]
    pub fn right_normal(&self, xi: [S; 1]) -> [S; 2] {
        let [tangent] = self.tangents(xi);
        let length = (tangent[0] * tangent[0] + tangent[1] * tangent[1]).sqrt();

        [tangent[1] / length, -tangent[0] / length]
    }
}

impl<S: Scalar, F: Shape<2, N>, const N: usize> Facet<S, F, 3, 2, N> {
    /// Returns the unit normal at `xi` by the right-hand rule: the nodes appear
    /// counter-clockwise seen from its tip, as for [`Face3::normal`](super::Face3::normal).
    #[must_use]
    pub fn normal(&self, xi: [S; 2]) -> [S; 3] {
        let [first, second] = self.tangents(xi);
        let normal = crate::vector::cross(&first, &second);
        let length = crate::vector::dot(&normal, &normal).sqrt();

        normal.map(|component| component / length)
    }
}

/// Returns the measure density of the facet map of `nodes` at `xi`, without the reference
/// measure.
fn raw_density<S: Scalar, F: Shape<R, N>, const D: usize, const R: usize, const N: usize>(
    nodes: &[[S; D]; N],
    xi: [S; R],
) -> S {
    gram_density(&jacobian(nodes, &F::derivatives(xi)))
}

impl<S, F, const D: usize, const R: usize, const N: usize> Integrable<S, D, R, N>
    for Facet<S, F, D, R, N>
where
    S: Scalar,
    F: Shape<R, N>,
{
    fn nodes(&self) -> &[[S; D]; N] {
        &self.nodes
    }

    fn shape(&self, xi: [S; R]) -> [S; N] {
        F::values(xi)
    }

    fn density(&self, xi: [S; R]) -> Result<S, Error> {
        let density = raw_density::<S, F, D, R, N>(&self.nodes, xi);

        if !(density.is_finite() && density > self.threshold) {
            return Err(Error::InvertedElement);
        }

        Ok(density * S::from_f64(F::REFERENCE_MEASURE))
    }
}

#[cfg(test)]
mod tests {
    use super::{Edge3, Facet, raw_density};
    use crate::Error;
    use crate::element::Integrable;
    use crate::element::shape::Line3;
    use crate::testing::{assert_all_close, assert_close};

    /// A straight quadratic edge from the origin to `(3, 4)`, five long.
    fn slanted() -> Edge3<f64> {
        Edge3::new([[0.0, 0.0], [3.0, 4.0], [1.5, 2.0]]).unwrap()
    }

    /// The right normal of a straight edge is its direction turned clockwise, of unit
    /// length, everywhere along the edge.
    #[test]
    fn right_normal_turns_the_direction_clockwise() {
        for xi in [-0.5, 0.0, 0.25, 0.75] {
            assert_all_close(&slanted().right_normal([xi]), &[0.8, -0.6], 1e-14);
        }
    }

    /// Integrating a constant gives the constant times the length.
    #[test]
    fn constants_integrate_to_constant_times_length() {
        let integral = slanted().integrate(&Edge3::<f64>::rule(), |_| 2.0).unwrap();

        assert_close(integral, 10.0, 1e-13);
    }

    /// A density is admissible only if it is finite and strictly above the threshold.
    #[test]
    fn density_must_exceed_the_threshold() {
        let edge = slanted();
        let density = raw_density::<f64, Line3, 2, 1, 3>(&edge.nodes, [0.25]);
        let at_threshold = Facet {
            threshold: density,
            ..edge
        };
        let collapsed = Facet {
            nodes: [[1.0, 1.0]; 3],
            ..edge
        };

        assert_eq!(at_threshold.density([0.25]), Err(Error::InvertedElement));
        assert_eq!(collapsed.density([0.25]), Err(Error::InvertedElement));
        assert!(edge.density([0.25]).is_ok());
    }
}
