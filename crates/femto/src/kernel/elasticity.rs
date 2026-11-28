//! Linear elasticity: the weak form `eps(v) : C : eps(u)` with Hooke's law.
//!
//! One implementation covers [`Tri3`](crate::element::Tri3) (plane strain or plane stress,
//! depending on how the [`LinearIsotropic`] material was built) and
//! [`Tet4`](crate::element::Tet4). See [`kernel`](super) for the layout of the arrays.
//!
//! The kernels use the small-strain measure. They are exact for small displacements and
//! blind to small rigid rotations, but large rotations produce spurious strain.

use crate::Scalar;
use crate::element::LinearSimplex;
use crate::material::{LinearIsotropic, small_strain};
use crate::vector::dot;

/// Writes the element stiffness matrix into `out`.
///
/// Entry `[a][b][i][j]` is
/// `V * (lambda * g_a[i] * g_b[j] + mu * g_a[j] * g_b[i] + mu * delta_ij * g_a . g_b)` with
/// `g` the shape gradients. The matrix is symmetric (`[a][b][i][j] == [b][a][j][i]`) and
/// positive semidefinite; its null space is the rigid body motions.
pub fn stiffness<S, C, const D: usize, const N: usize>(
    cell: &C,
    material: &LinearIsotropic<S>,
    out: &mut [[[[S; D]; D]; N]; N],
) where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    let volume = cell.measure();
    let gradients = cell.gradients();

    for (row, test) in out.iter_mut().zip(gradients) {
        for (block, trial) in row.iter_mut().zip(gradients) {
            *block = stiffness_block(material, volume, test, trial);
        }
    }
}

/// Returns the `D x D` block coupling the node with shape gradient `test` to the node with
/// shape gradient `trial`.
pub(crate) fn stiffness_block<S: Scalar, const D: usize>(
    material: &LinearIsotropic<S>,
    volume: S,
    test: &[S; D],
    trial: &[S; D],
) -> [[S; D]; D] {
    let diagonal = material.mu() * dot(test, trial);

    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let coupling =
                material.lambda() * test[i] * trial[j] + material.mu() * test[j] * trial[i];

            if i == j {
                volume * (coupling + diagonal)
            } else {
                volume * coupling
            }
        })
    })
}

/// Writes the internal nodal forces for the nodal `displacements` into `out`, without
/// forming the stiffness matrix.
///
/// The result equals the stiffness matrix times the displacements. It is the element
/// contribution to a matrix-free operator application and to a residual.
pub fn internal_force<S, C, const D: usize, const N: usize>(
    cell: &C,
    material: &LinearIsotropic<S>,
    displacements: &[[S; D]; N],
    out: &mut [[S; D]; N],
) where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    let stress = stress(cell, material, displacements);
    let volume = cell.measure();

    for (force, gradient) in out.iter_mut().zip(cell.gradients()) {
        for (component, row) in force.iter_mut().zip(&stress) {
            *component = volume * dot(row, gradient);
        }
    }
}

/// Returns the small-strain tensor of the cell for the nodal `displacements`.
#[must_use]
pub fn strain<S, C, const D: usize, const N: usize>(
    cell: &C,
    displacements: &[[S; D]; N],
) -> [[S; D]; D]
where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    small_strain(&cell.vector_gradient(displacements))
}

/// Returns the stress tensor of the cell for the nodal `displacements`. It is constant over
/// the cell.
#[must_use]
pub fn stress<S, C, const D: usize, const N: usize>(
    cell: &C,
    material: &LinearIsotropic<S>,
    displacements: &[[S; D]; N],
) -> [[S; D]; D]
where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    material.stress(&strain(cell, displacements))
}

/// Returns the strain energy stored in the cell for the nodal `displacements`.
///
/// Equals half the displacements times the internal forces.
#[must_use]
pub fn strain_energy<S, C, const D: usize, const N: usize>(
    cell: &C,
    material: &LinearIsotropic<S>,
    displacements: &[[S; D]; N],
) -> S
where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    cell.measure() * material.energy_density(&strain(cell, displacements))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{internal_force, stiffness, strain, strain_energy};
    use crate::element::{AffineCell, LinearSimplex, Tet4, Tri3};
    use crate::material::LinearIsotropic;
    use crate::testing::assert_close;

    /// An irregular triangle.
    const TRIANGLE: [[f64; 2]; 3] = [[0.5, -1.0], [3.0, 0.25], [1.0, 2.0]];

    /// An irregular tetrahedron.
    const TETRAHEDRON: [[f64; 3]; 4] = [
        [0.5, -1.0, 0.25],
        [3.0, 0.25, 0.0],
        [1.0, 2.0, -0.5],
        [1.5, 0.5, 2.0],
    ];

    /// The material used by the tests: `lambda = mu = 80`.
    fn material() -> LinearIsotropic<f64> {
        LinearIsotropic::from_young_poisson(200.0, 0.25).unwrap()
    }

    /// Returns the nodal displacements `u(x) = gradient * x + offset` at the cell's vertices.
    fn affine_displacements<C, const D: usize, const N: usize>(
        cell: &C,
        gradient: &[[f64; D]; D],
        offset: &[f64; D],
    ) -> [[f64; D]; N]
    where
        C: AffineCell<f64, D, D, N>,
    {
        cell.vertices().map(|vertex| {
            core::array::from_fn(|i| {
                offset[i] + (0..D).map(|j| gradient[i][j] * vertex[j]).sum::<f64>()
            })
        })
    }

    /// Multiplies the block stiffness matrix with nodal displacements.
    fn multiply<const D: usize, const N: usize>(
        matrix: &[[[[f64; D]; D]; N]; N],
        displacements: &[[f64; D]; N],
    ) -> [[f64; D]; N] {
        core::array::from_fn(|a| {
            core::array::from_fn(|i| {
                (0..N)
                    .flat_map(|b| (0..D).map(move |j| (b, j)))
                    .map(|(b, j)| matrix[a][b][i][j] * displacements[b][j])
                    .sum()
            })
        })
    }

    /// Returns the inner product of two nodal vector fields.
    fn inner<const D: usize, const N: usize>(a: &[[f64; D]; N], b: &[[f64; D]; N]) -> f64 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(left, right)| left * right)
            .sum()
    }

    /// Asserts that a block matrix equals its transpose: `[a][b][i][j] == [b][a][j][i]`.
    fn assert_symmetric<const D: usize, const N: usize>(matrix: &[[[[f64; D]; D]; N]; N]) {
        for (a, row) in matrix.iter().enumerate() {
            for (b, block) in row.iter().enumerate() {
                for (i, block_row) in block.iter().enumerate() {
                    for (j, &entry) in block_row.iter().enumerate() {
                        assert_close(entry, matrix[b][a][j][i], 1e-12);
                    }
                }
            }
        }
    }

    /// Asserts the properties every elastic element stiffness must have, for one cell and
    /// one displacement field.
    fn assert_stiffness_properties<C, const D: usize, const N: usize>(
        cell: &C,
        displacements: &[[f64; D]; N],
    ) where
        C: LinearSimplex<f64, D, N>,
    {
        let mut matrix = [[[[0.0; D]; D]; N]; N];
        let mut forces = [[0.0; D]; N];
        stiffness(cell, &material(), &mut matrix);
        internal_force(cell, &material(), displacements, &mut forces);

        let product = multiply(&matrix, displacements);
        let scale = 1.0 + inner(displacements, displacements);
        let energy = strain_energy(cell, &material(), displacements);

        assert_symmetric(&matrix);

        for (force, expected) in forces.iter().flatten().zip(product.iter().flatten()) {
            assert_close(*force, *expected, 1e-10 * scale);
        }

        assert!(energy >= 0.0, "strain energy {energy} is negative");
        assert_close(inner(displacements, &product), 2.0 * energy, 1e-9 * scale);
    }

    /// A rigid translation produces neither strain nor force.
    #[test]
    fn rigid_translation_produces_no_strain() {
        let cell = Tet4::new(TETRAHEDRON).unwrap();
        let displacements = affine_displacements(&cell, &[[0.0; 3]; 3], &[0.3, -1.2, 2.0]);
        let mut forces = [[1.0; 3]; 4];

        internal_force(&cell, &material(), &displacements, &mut forces);

        assert!(
            strain(&cell, &displacements)
                .iter()
                .flatten()
                .all(|e| e.abs() < 1e-15)
        );
        assert!(forces.iter().flatten().all(|force| force.abs() < 1e-12));
    }

    /// An infinitesimal rigid rotation, a skew displacement gradient, produces neither
    /// strain nor force. This is the small-strain version of rotation invariance.
    #[test]
    fn infinitesimal_rotation_produces_no_strain() {
        let triangle = Tri3::new(TRIANGLE).unwrap();
        let tetrahedron = Tet4::new(TETRAHEDRON).unwrap();
        let planar = affine_displacements(&triangle, &[[0.0, -0.2], [0.2, 0.0]], &[1.0, 2.0]);
        let spatial = affine_displacements(
            &tetrahedron,
            &[[0.0, -0.3, 0.2], [0.3, 0.0, -0.1], [-0.2, 0.1, 0.0]],
            &[0.0; 3],
        );

        assert!(
            strain(&triangle, &planar)
                .iter()
                .flatten()
                .all(|e| e.abs() < 1e-15)
        );
        assert!(
            strain(&tetrahedron, &spatial)
                .iter()
                .flatten()
                .all(|e| e.abs() < 1e-15)
        );
        assert_close(
            strain_energy(&tetrahedron, &material(), &spatial),
            0.0,
            1e-12,
        );
    }

    /// A linear displacement field is reproduced exactly: the element strain is the
    /// symmetric part of the field's gradient.
    #[test]
    fn linear_displacement_gives_the_exact_strain() {
        let cell = Tet4::new(TETRAHEDRON).unwrap();
        let gradient = [[1e-3, 4e-3, 0.0], [0.0, -2e-3, 6e-3], [2e-3, 0.0, 3e-3]];
        let displacements = affine_displacements(&cell, &gradient, &[0.1, 0.2, 0.3]);

        let strain = strain(&cell, &displacements);

        for i in 0..3 {
            for j in 0..3 {
                let expected = f64::midpoint(gradient[i][j], gradient[j][i]);

                assert_close(strain[i][j], expected, 1e-15);
            }
        }
    }

    /// Uniaxial strain of a triangle stores `V * (lambda / 2 + mu) * eps^2`.
    #[test]
    fn uniaxial_strain_energy_matches_the_closed_form() {
        let cell = Tri3::new(TRIANGLE).unwrap();
        let displacements = affine_displacements(&cell, &[[0.01, 0.0], [0.0, 0.0]], &[0.0; 2]);

        let energy = strain_energy(&cell, &material(), &displacements);

        assert_close(energy, cell.measure() * (40.0 + 80.0) * 1e-4, 1e-14);
    }

    /// The internal forces of any displacement field are in equilibrium: they sum to zero.
    #[test]
    fn internal_forces_are_self_equilibrated() {
        let cell = Tet4::new(TETRAHEDRON).unwrap();
        let displacements = [
            [0.1, 0.0, -0.2],
            [0.0, 0.3, 0.1],
            [-0.1, 0.2, 0.0],
            [0.2, -0.1, 0.3],
        ];
        let mut forces = [[0.0; 3]; 4];

        internal_force(&cell, &material(), &displacements, &mut forces);

        for axis in 0..3 {
            assert_close(forces.iter().map(|force| force[axis]).sum(), 0.0, 1e-11);
        }
    }

    proptest! {
        /// Triangle stiffness: symmetric, positive semidefinite, consistent with the
        /// matrix-free force and with the strain energy, for arbitrary displacements.
        #[test]
        fn triangle_stiffness_is_symmetric_positive_semidefinite(
            displacements in prop::array::uniform3(prop::array::uniform2(-1.0_f64..1.0)),
        ) {
            assert_stiffness_properties(&Tri3::new(TRIANGLE).unwrap(), &displacements);
        }

        /// Tetrahedron stiffness: the same properties in three dimensions.
        #[test]
        fn tetrahedron_stiffness_is_symmetric_positive_semidefinite(
            displacements in prop::array::uniform4(prop::array::uniform3(-1.0_f64..1.0)),
        ) {
            assert_stiffness_properties(&Tet4::new(TETRAHEDRON).unwrap(), &displacements);
        }
    }
}
