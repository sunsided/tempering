//! Vertex buffers of `glam` vectors viewed as node coordinate arrays, without copying.

use bytemuck::Pod;
use femto_core::mesh::MeshView;
use femto_core::{Error, Index, Scalar};
use glam::{DVec2, DVec3, Vec2, Vec3};

/// A `glam` vector with exactly the memory layout of an array of its coordinates.
///
/// Implemented for `Vec2`, `Vec3`, `DVec2` and `DVec3`; a compile-time assertion checks
/// that each has the size and alignment of its array. Implement it for a type of your own
/// only if the same holds there: the slice views are safe either way, but panic on a type
/// whose size differs from that of [`Array`](Self::Array).
pub trait Coordinates: Pod {
    /// The scalar type of the coordinates.
    type Scalar: Scalar;

    /// The coordinates as an array, `[Self::Scalar; D]`.
    type Array: Pod;
}

/// Implements [`Coordinates`] for a vector type and proves at compile time that the vector
/// and its coordinate array have the same size and alignment.
macro_rules! impl_coordinates {
    ($($vector:ty => [$scalar:ty; $dim:literal]),* $(,)?) => {
        $(
            impl Coordinates for $vector {
                type Scalar = $scalar;
                type Array = [$scalar; $dim];
            }

            const _: () = assert!(
                size_of::<$vector>() == size_of::<[$scalar; $dim]>()
                    && align_of::<$vector>() == align_of::<[$scalar; $dim]>()
            );
        )*
    };
}

impl_coordinates! {
    Vec2 => [f32; 2],
    Vec3 => [f32; 3],
    DVec2 => [f64; 2],
    DVec3 => [f64; 3],
}

/// Views a slice of vectors as a slice of coordinate arrays, the node storage of `femto`.
///
/// No data is copied; the result borrows `vectors`.
///
/// # Examples
///
/// ```
/// use femto_glam::as_arrays;
/// use glam::Vec2;
///
/// let positions = [Vec2::new(0.0, 1.0), Vec2::new(2.0, 3.0)];
///
/// assert_eq!(as_arrays(&positions), &[[0.0, 1.0], [2.0, 3.0]]);
/// ```
#[must_use]
pub fn as_arrays<V: Coordinates>(vectors: &[V]) -> &[V::Array] {
    bytemuck::cast_slice(vectors)
}

/// Views a mutable slice of vectors as coordinate arrays, for a solver that writes nodal
/// positions or displacements in place.
///
/// # Examples
///
/// ```
/// use femto_glam::as_arrays_mut;
/// use glam::DVec3;
///
/// let mut positions = [DVec3::ZERO; 2];
/// as_arrays_mut(&mut positions)[1][2] = 5.0;
///
/// assert_eq!(positions[1], DVec3::new(0.0, 0.0, 5.0));
/// ```
#[must_use]
pub fn as_arrays_mut<V: Coordinates>(vectors: &mut [V]) -> &mut [V::Array] {
    bytemuck::cast_slice_mut(vectors)
}

/// Views a slice of coordinate arrays as a slice of vectors. The inverse of [`as_arrays`].
///
/// # Examples
///
/// ```
/// use femto_glam::from_arrays;
/// use glam::Vec3;
///
/// let nodes = [[1.0_f32, 0.0, 0.0], [0.0, 2.0, 0.0]];
/// let positions: &[Vec3] = from_arrays(&nodes);
///
/// assert_eq!(positions[0].cross(positions[1]), Vec3::new(0.0, 0.0, 2.0));
/// ```
#[must_use]
pub fn from_arrays<V: Coordinates>(arrays: &[V::Array]) -> &[V] {
    bytemuck::cast_slice(arrays)
}

/// Views a mutable slice of coordinate arrays as vectors. The inverse of [`as_arrays_mut`].
///
/// # Examples
///
/// ```
/// use femto_glam::from_arrays_mut;
/// use glam::Vec2;
///
/// let mut nodes = [[1.0_f32, 2.0], [3.0, 4.0]];
///
/// for position in from_arrays_mut::<Vec2>(&mut nodes) {
///     *position = position.perp();
/// }
///
/// assert_eq!(nodes, [[-2.0, 1.0], [-4.0, 3.0]]);
/// ```
#[must_use]
pub fn from_arrays_mut<V: Coordinates>(arrays: &mut [V::Array]) -> &mut [V] {
    bytemuck::cast_slice_mut(arrays)
}

/// Borrows a vertex buffer and its connectivity as a mesh.
///
/// `positions` is used in place. The dimension follows from the vector type and the cell
/// type from the number of nodes per cell: triangles on `Vec2`, tetrahedra on `Vec3`.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if a cell refers to a node that does not exist.
pub fn mesh<'a, V, I, const D: usize, const N: usize>(
    positions: &'a [V],
    cells: &'a [[I; N]],
) -> Result<MeshView<'a, V::Scalar, I, D, N>, Error>
where
    V: Coordinates<Array = [<V as Coordinates>::Scalar; D]>,
    I: Index,
{
    MeshView::new(as_arrays(positions), cells)
}
