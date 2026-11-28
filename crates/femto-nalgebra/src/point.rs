//! Cell vertices as `nalgebra` points.

use nalgebra::{Point, Scalar};

/// Converts the vertices of a cell into coordinate arrays, the form the element
/// constructors and [`MeshView`](femto_core::mesh::MeshView) take.
///
/// # Examples
///
/// ```
/// use femto_core::element::{AffineCell, Tri3};
/// use femto_nalgebra::vertices;
/// use nalgebra::Point2;
///
/// let corners = [Point2::new(0.0_f64, 0.0), Point2::new(2.0, 0.0), Point2::new(0.0, 1.0)];
/// let cell = Tri3::new(vertices(&corners))?;
///
/// assert_eq!(cell.measure(), 1.0);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[must_use]
pub fn vertices<S, const D: usize, const N: usize>(points: &[Point<S, D>; N]) -> [[S; D]; N]
where
    S: Scalar + Copy,
{
    core::array::from_fn(|vertex| core::array::from_fn(|axis| points[vertex][axis]))
}

/// Converts coordinate arrays into points. The inverse of [`vertices`].
///
/// # Examples
///
/// ```
/// use femto_nalgebra::points;
/// use nalgebra::Point3;
///
/// let [a, b] = points(&[[0.0_f32, 0.0, 0.0], [1.0, 2.0, 2.0]]);
///
/// assert_eq!(b, Point3::new(1.0, 2.0, 2.0));
/// assert_eq!((b - a).norm(), 3.0);
/// ```
#[must_use]
pub fn points<S, const D: usize, const N: usize>(vertices: &[[S; D]; N]) -> [Point<S, D>; N]
where
    S: Scalar + Copy,
{
    vertices.map(Point::from)
}
