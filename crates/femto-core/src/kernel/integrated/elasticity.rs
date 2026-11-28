//! Linear elasticity `eps(v) : C : eps(u)` on any element.

use crate::element::Element;
use crate::kernel::elasticity::stiffness_block;
use crate::material::{LinearIsotropic, small_strain};
use crate::vector::dot;
use crate::{Error, Scalar};

/// Writes the element stiffness matrix into `out`, in the block layout `[a][b][i][j]`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn stiffness<S, E, const D: usize, const N: usize>(
    element: &E,
    material: &LinearIsotropic<S>,
    out: &mut [[[[S; D]; D]; N]; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [[[[S::ZERO; D]; D]; N]; N];

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let weight = point.weight * evaluation.density;

        for (row, test) in out.iter_mut().zip(&evaluation.gradients) {
            for (block, trial) in row.iter_mut().zip(&evaluation.gradients) {
                let contribution = stiffness_block(material, weight, test, trial);

                for (target, source) in block
                    .iter_mut()
                    .flatten()
                    .zip(contribution.iter().flatten())
                {
                    *target += *source;
                }
            }
        }
    }

    Ok(())
}

/// Writes the internal nodal forces for the nodal `displacements` into `out`, without
/// forming the stiffness matrix.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn internal_force<S, E, const D: usize, const N: usize>(
    element: &E,
    material: &LinearIsotropic<S>,
    displacements: &[[S; D]; N],
    out: &mut [[S; D]; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [[S::ZERO; D]; N];

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let weight = point.weight * evaluation.density;
        let stress = material.stress(&small_strain(&evaluation.vector_gradient(displacements)));

        for (force, gradient) in out.iter_mut().zip(&evaluation.gradients) {
            for (component, row) in force.iter_mut().zip(&stress) {
                *component += weight * dot(row, gradient);
            }
        }
    }

    Ok(())
}

/// Writes the diagonal of the element stiffness matrix, one `D`-vector per node, into
/// `out`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn diagonal<S, E, const D: usize, const N: usize>(
    element: &E,
    material: &LinearIsotropic<S>,
    out: &mut [[S; D]; N],
) -> Result<(), Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    *out = [[S::ZERO; D]; N];

    let coupling = material.lambda() + material.mu();

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let weight = point.weight * evaluation.density;

        for (entry, gradient) in out.iter_mut().zip(&evaluation.gradients) {
            let shear = material.mu() * dot(gradient, gradient);

            for (component, &slope) in entry.iter_mut().zip(gradient) {
                *component += weight * (coupling * slope * slope + shear);
            }
        }
    }

    Ok(())
}

/// Returns the strain energy stored in the cell for the nodal `displacements`.
///
/// # Errors
///
/// Returns [`Error::InvertedElement`] if the cell folds over at a quadrature point.
pub fn strain_energy<S, E, const D: usize, const N: usize>(
    element: &E,
    material: &LinearIsotropic<S>,
    displacements: &[[S; D]; N],
) -> Result<S, Error>
where
    S: Scalar,
    E: Element<S, D, N>,
{
    let mut energy = S::ZERO;

    for point in E::stiffness_rule().as_ref() {
        let evaluation = element.evaluate(point.position)?;
        let strain = small_strain(&evaluation.vector_gradient(displacements));

        energy += point.weight * evaluation.density * material.energy_density(&strain);
    }

    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::{diagonal, internal_force, stiffness, strain_energy};
    use crate::element::{Element, Hex8, Integrable, Quad8, Tet4, Tet10};
    use crate::kernel;
    use crate::material::LinearIsotropic;
    use crate::testing::{assert_all_close, assert_close};

    /// The material used by the tests: `lambda = mu = 80`.
    fn material() -> LinearIsotropic<f64> {
        LinearIsotropic::from_young_poisson(200.0, 0.25).unwrap()
    }

    /// Returns a smooth but non-polynomial displacement field at the element's nodes.
    fn wavy<E: Element<f64, D, N>, const D: usize, const N: usize>(element: &E) -> [[f64; D]; N] {
        element.nodes().map(|node| {
            core::array::from_fn(|i| {
                0.01 * (node.iter().sum::<f64>() + f64::from(u8::try_from(i).unwrap())).sin()
            })
        })
    }

    /// Asserts that the matrix is symmetric, agrees with the matrix-free force and the
    /// diagonal, and that the energy is half the work of the internal forces.
    fn assert_consistent<E: Element<f64, D, N>, const D: usize, const N: usize>(element: &E) {
        let mut matrix = [[[[0.0; D]; D]; N]; N];
        let mut forces = [[0.0; D]; N];
        let mut diagonal_entries = [[0.0; D]; N];
        let displacements = wavy(element);

        stiffness(element, &material(), &mut matrix).unwrap();
        internal_force(element, &material(), &displacements, &mut forces).unwrap();
        diagonal(element, &material(), &mut diagonal_entries).unwrap();

        let mut work = 0.0;

        for a in 0..N {
            for i in 0..D {
                let product: f64 = (0..N)
                    .flat_map(|b| (0..D).map(move |j| (b, j)))
                    .map(|(b, j)| matrix[a][b][i][j] * displacements[b][j])
                    .sum();

                assert_close(forces[a][i], product, 1e-12);
                assert_close(diagonal_entries[a][i], matrix[a][a][i][i], 1e-12);
                work += forces[a][i] * displacements[a][i];

                for b in 0..N {
                    for j in 0..D {
                        assert_close(matrix[a][b][i][j], matrix[b][a][j][i], 1e-11);
                    }
                }
            }
        }

        let energy = strain_energy(element, &material(), &displacements).unwrap();

        assert_close(work, 2.0 * energy, 1e-12);
    }

    /// The quadrature kernel equals the closed form on a tetrahedron.
    #[test]
    fn affine_tetrahedron_matches_the_closed_form() {
        let cell = Tet4::new([
            [0.5, -1.0, 0.25],
            [3.0, 0.25, 0.0],
            [1.0, 2.0, -0.5],
            [1.5, 0.5, 2.0],
        ])
        .unwrap();
        let mut closed = [[[[0.0; 3]; 3]; 4]; 4];
        let mut integrated = [[[[0.0; 3]; 3]; 4]; 4];

        kernel::elasticity::stiffness(&cell, &material(), &mut closed);
        stiffness(&cell, &material(), &mut integrated).unwrap();

        assert_all_close(
            closed.as_flattened().as_flattened().as_flattened(),
            integrated.as_flattened().as_flattened().as_flattened(),
            1e-12,
        );
    }

    /// Hexahedra, quadratic tetrahedra and serendipity quadrilaterals are consistent.
    #[test]
    fn higher_elements_are_consistent() {
        let hexahedron = Hex8::new([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.2, 1.1, 1.1],
            [0.0, 1.0, 1.0],
        ])
        .unwrap();
        let tetrahedron = Tet10::new([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.05, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ])
        .unwrap();
        let quadrilateral = Quad8::new([
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [2.1, 0.5],
            [1.0, 1.0],
            [0.0, 0.5],
        ])
        .unwrap();

        assert_consistent(&hexahedron);
        assert_consistent(&tetrahedron);
        assert_consistent(&quadrilateral);
    }

    /// A rigid translation of a distorted hexahedron produces no force.
    #[test]
    fn translation_produces_no_force() {
        let cell = Hex8::new([
            [0.0, 0.0, 0.0],
            [1.0, 0.1, 0.0],
            [1.0, 1.0, 0.2],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.2, 1.1, 1.1],
            [0.0, 1.0, 1.0],
        ])
        .unwrap();
        let mut forces = [[1.0; 3]; 8];

        internal_force(&cell, &material(), &[[0.3, -0.2, 0.1]; 8], &mut forces).unwrap();

        assert!(forces.iter().flatten().all(|force| force.abs() < 1e-13));
        assert_close(
            cell.integrate(&Hex8::<f64>::mass_rule(), |_| 1.0).unwrap(),
            cell.volume().unwrap(),
            0.0,
        );
    }
}
