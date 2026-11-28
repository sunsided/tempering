//! Load vectors `v * f` on any [`Integrable`] cell, volume or boundary.

use crate::element::Integrable;
use crate::quadrature::QuadraturePoint;
use crate::{Error, Scalar};

/// Writes the load vector of a scalar density into `out`: the integral of each node's
/// shape function times `source` over the cell.
///
/// `source` receives the position of each quadrature point in space.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn scalar<S, C, F, const D: usize, const R: usize, const N: usize>(
    cell: &C,
    rule: &[QuadraturePoint<S, R>],
    mut source: F,
    out: &mut [S; N],
) -> Result<(), Error>
where
    S: Scalar,
    C: Integrable<S, D, R, N>,
    F: FnMut([S; D]) -> S,
{
    let mut components = [[S::ZERO; 1]; N];

    vector(cell, rule, |position| [source(position)], &mut components)?;
    *out = components.map(|[value]| value);

    Ok(())
}

/// Writes the load vector of a vector density with `K` components into `out`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn vector<S, C, F, const D: usize, const R: usize, const N: usize, const K: usize>(
    cell: &C,
    rule: &[QuadraturePoint<S, R>],
    mut source: F,
    out: &mut [[S; K]; N],
) -> Result<(), Error>
where
    S: Scalar,
    C: Integrable<S, D, R, N>,
    F: FnMut([S; D]) -> [S; K],
{
    *out = [[S::ZERO; K]; N];

    for point in rule {
        let value = source(cell.position(point.position));
        let shape = cell.shape(point.position);
        let weight = point.weight * cell.density(point.position)?;

        for (node, &share) in out.iter_mut().zip(&shape) {
            for (entry, &component) in node.iter_mut().zip(&value) {
                *entry += weight * share * component;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{scalar, vector};
    use crate::element::{Edge3, Element, Face4, Face6, Quad8};
    use crate::testing::{assert_all_close, assert_close};

    /// A uniform load on a straight quadratic edge splits `1 : 4 : 1` (Simpson).
    #[test]
    fn uniform_edge_load_follows_simpson() {
        let edge = Edge3::new([[0.0, 0.0], [6.0, 0.0], [3.0, 0.0]]).unwrap();
        let mut out = [0.0; 3];

        scalar(&edge, &Edge3::<f64>::rule(), |_| 1.0, &mut out).unwrap();

        assert_all_close(&out, &[1.0, 1.0, 4.0], 1e-14);
    }

    /// A uniform traction on a serendipity quadrilateral sums to the traction times area,
    /// with negative corner shares, the classic serendipity property.
    #[test]
    fn serendipity_body_load_has_negative_corners() {
        let cell = Quad8::new([
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [1.0, 2.0],
            [0.0, 1.0],
        ])
        .unwrap();
        let mut out = [[0.0; 2]; 8];

        vector(
            &cell,
            Quad8::<f64>::mass_rule().as_ref(),
            |_| [3.0, 0.0],
            &mut out,
        )
        .unwrap();

        assert_close(out.iter().map(|f| f[0]).sum(), 12.0, 1e-13);
        assert_close(out[0][0], -1.0, 1e-13);
        assert_close(out[4][0], 4.0, 1e-13);
    }

    /// The bilinear and quadratic faces integrate their area exactly when flat.
    #[test]
    fn flat_faces_carry_their_area() {
        let square = Face4::new([
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [2.0, 3.0, 1.0],
            [0.0, 3.0, 1.0],
        ])
        .unwrap();
        let triangle = Face6::new([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        .unwrap();
        let mut corners = [0.0; 4];
        let mut quadratic = [0.0; 6];

        scalar(&square, &Face4::<f64>::rule(), |_| 1.0, &mut corners).unwrap();
        scalar(&triangle, &Face6::<f64>::rule(), |_| 1.0, &mut quadratic).unwrap();

        assert_all_close(&corners, &[1.5; 4], 1e-14);
        assert_close(quadratic.iter().sum(), 2.0, 1e-14);
        assert_all_close(&quadratic[..3], &[0.0; 3], 1e-14);
        assert_close(square.normal([0.0, 0.0])[2], 1.0, 1e-15);
    }
}
