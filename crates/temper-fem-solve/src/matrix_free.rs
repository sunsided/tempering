//! Global operators applied element by element, without a matrix.
//!
//! A matrix-free operator stores nothing but a [`MeshView`] and its coefficients. Every
//! application rebuilds each cell from its vertices, gathers the nodal values, applies the
//! element kernel and scatters the result. That trades arithmetic for memory: no pattern,
//! no values, no assembly pass, which is the right trade on targets where the matrix would
//! not fit, and for meshes that move.
//!
//! Both operators implement [`LinearOperator`] and [`Diagonal`] and are interchangeable
//! with an assembled [`CsrView`](crate::CsrView) in every solver. The agreement of the two
//! paths is part of the test suite.

use temper_fem_core::element::{AffineCell, LinearSimplex, SimplexVertices};
use temper_fem_core::kernel;
use temper_fem_core::material::LinearIsotropic;
use temper_fem_core::mesh::MeshView;
use temper_fem_core::operator::LinearOperator;
use temper_fem_core::{Error, Index, Scalar, ensure_len};

use crate::Diagonal;

/// The diffusion operator `-div(k grad u)` on a mesh, one degree of freedom per node.
///
/// # Examples
///
/// ```
/// use temper_fem_core::mesh::MeshView;
/// use temper_fem_solve::LinearOperator;
/// use temper_fem_solve::matrix_free::Diffusion;
///
/// let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
/// let cells = [[0_u32, 1, 2], [0, 2, 3]];
/// let operator = Diffusion::new(MeshView::new(&nodes, &cells)?, 1.0);
/// let mut out = [0.0; 4];
///
/// // A constant field has no gradient, so the operator maps it to zero.
/// operator.apply(&[5.0; 4], &mut out, &mut [])?;
///
/// assert_eq!(out, [0.0; 4]);
/// # Ok::<(), temper_fem_solve::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Diffusion<'a, S, I, const D: usize, const N: usize> {
    /// The mesh the operator is discretized on.
    mesh: MeshView<'a, S, I, D, N>,
    /// Isotropic conductivity, the same for all cells.
    conductivity: S,
}

impl<'a, S, I, const D: usize, const N: usize> Diffusion<'a, S, I, D, N> {
    /// Creates the operator for a mesh and a uniform conductivity.
    #[must_use]
    pub const fn new(mesh: MeshView<'a, S, I, D, N>, conductivity: S) -> Self {
        Self { mesh, conductivity }
    }
}

impl<S, I, const D: usize, const N: usize> LinearOperator<S> for Diffusion<'_, S, I, D, N>
where
    S: Scalar,
    I: Index,
    [[S; D]; N]: SimplexVertices<S, D, N>,
{
    fn dim(&self) -> usize {
        self.mesh.node_count()
    }

    /// Fails with [`Error::DegenerateElement`] if the mesh contains a degenerate cell.
    fn apply(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        let mut local = [S::ZERO; N];

        for cell in 0..self.mesh.cell_count() {
            let values = self.mesh.gather::<1>(cell, x)?.map(|[value]| value);
            kernel::diffusion::apply(
                &self.mesh.cell(cell)?,
                self.conductivity,
                &values,
                &mut local,
            );
            self.mesh
                .scatter_add(cell, &local.map(|value| [value]), out)?;
        }

        Ok(())
    }
}

impl<S, I, const D: usize, const N: usize> Diagonal<S> for Diffusion<'_, S, I, D, N>
where
    S: Scalar,
    I: Index,
    [[S; D]; N]: SimplexVertices<S, D, N>,
{
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        for cell in 0..self.mesh.cell_count() {
            let geometry = self.mesh.cell(cell)?;
            let factor = self.conductivity * geometry.measure();
            let local = geometry
                .gradients()
                .map(|gradient| [factor * squared_norm(&gradient)]);

            self.mesh.scatter_add(cell, &local, out)?;
        }

        Ok(())
    }
}

/// The operator of linear elasticity on a mesh, `D` degrees of freedom per node, numbered
/// `node * D + component`.
#[derive(Debug, Clone, Copy)]
pub struct Elasticity<'a, S, I, const D: usize, const N: usize> {
    /// The mesh the operator is discretized on.
    mesh: MeshView<'a, S, I, D, N>,
    /// The material, the same for all cells.
    material: LinearIsotropic<S>,
}

impl<'a, S, I, const D: usize, const N: usize> Elasticity<'a, S, I, D, N> {
    /// Creates the operator for a mesh and a uniform material.
    #[must_use]
    pub const fn new(mesh: MeshView<'a, S, I, D, N>, material: LinearIsotropic<S>) -> Self {
        Self { mesh, material }
    }
}

impl<S, I, const D: usize, const N: usize> LinearOperator<S> for Elasticity<'_, S, I, D, N>
where
    S: Scalar,
    I: Index,
    [[S; D]; N]: SimplexVertices<S, D, N>,
{
    fn dim(&self) -> usize {
        self.mesh.node_count() * D
    }

    /// Fails with [`Error::DegenerateElement`] if the mesh contains a degenerate cell.
    fn apply(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        let mut forces = [[S::ZERO; D]; N];

        for cell in 0..self.mesh.cell_count() {
            let displacements = self.mesh.gather::<D>(cell, x)?;
            kernel::elasticity::internal_force(
                &self.mesh.cell(cell)?,
                &self.material,
                &displacements,
                &mut forces,
            );
            self.mesh.scatter_add(cell, &forces, out)?;
        }

        Ok(())
    }
}

impl<S, I, const D: usize, const N: usize> Diagonal<S> for Elasticity<'_, S, I, D, N>
where
    S: Scalar,
    I: Index,
    [[S; D]; N]: SimplexVertices<S, D, N>,
{
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        let (lambda, mu) = (self.material.lambda(), self.material.mu());

        for cell in 0..self.mesh.cell_count() {
            let geometry = self.mesh.cell(cell)?;
            let volume = geometry.measure();
            let local = geometry.gradients().map(|gradient| {
                let shear = mu * squared_norm(&gradient);

                gradient.map(|slope| volume * ((lambda + mu) * slope * slope + shear))
            });

            self.mesh.scatter_add(cell, &local, out)?;
        }

        Ok(())
    }
}

/// Returns the squared Euclidean length of a small vector.
fn squared_norm<S: Scalar, const D: usize>(vector: &[S; D]) -> S {
    vector
        .iter()
        .fold(S::ZERO, |sum, &component| sum + component * component)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use temper_fem_core::material::LinearIsotropic;
    use temper_fem_core::mesh::MeshView;
    use temper_fem_core::operator::LinearOperator;

    use super::{Diffusion, Elasticity};
    use crate::csr::{build_pattern, pattern_capacity};
    use crate::testing::{Dense, assert_all_close, assert_close, unit_cube, unit_square};
    use crate::{CsrMut, Diagonal, assembly};

    /// Asserts that an assembled matrix and a matrix-free operator are the same linear map
    /// with the same diagonal, and that the map is symmetric.
    #[expect(
        clippy::needless_range_loop,
        reason = "the indices are the mathematical subject of the assertion"
    )]
    fn assert_same_operator(
        assembled: &impl Diagonal<f64>,
        matrix_free: &impl Diagonal<f64>,
        tolerance: f64,
    ) {
        let dim = assembled.dim();
        let left = Dense::from_operator(assembled);
        let right = Dense::from_operator(matrix_free);
        let mut left_diagonal = vec![0.0; dim];
        let mut right_diagonal = vec![0.0; dim];
        assembled.diagonal(&mut left_diagonal).unwrap();
        matrix_free.diagonal(&mut right_diagonal).unwrap();

        assert_eq!(matrix_free.dim(), dim);
        assert_all_close(&left.entries, &right.entries, tolerance);
        assert_all_close(&left_diagonal, &right_diagonal, tolerance);

        for i in 0..dim {
            assert_close(right_diagonal[i], right.get(i, i), tolerance);

            for j in 0..i {
                assert_close(right.get(i, j), right.get(j, i), tolerance);
            }
        }
    }

    /// Storage for an assembled matrix: offsets, columns and values.
    struct Storage {
        /// Row offsets.
        offsets: Vec<u32>,
        /// Column indices, truncated to the entries in use.
        columns: Vec<u32>,
        /// Values, zero-initialized.
        values: Vec<f64>,
    }

    impl Storage {
        /// Builds the pattern of a mesh with `components` degrees of freedom per node.
        fn for_mesh<const N: usize>(cells: &[[u32; N]], nodes: usize, components: usize) -> Self {
            let mut offsets = vec![0; nodes * components + 1];
            let mut columns = vec![0; pattern_capacity::<N>(cells.len(), components)];
            let nnz = build_pattern(cells, nodes, components, &mut offsets, &mut columns).unwrap();
            columns.truncate(nnz);

            Self {
                offsets,
                columns,
                values: vec![0.0; nnz],
            }
        }

        /// Borrows the storage as a writable matrix.
        fn matrix(&mut self) -> CsrMut<'_, f64> {
            CsrMut::new(&self.offsets, &self.columns, &mut self.values).unwrap()
        }
    }

    /// Diffusion on triangles: assembled and matrix-free agree.
    #[test]
    fn diffusion_on_triangles_matches_assembly() {
        let (nodes, cells) = unit_square(3);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 1);
        let mut matrix = storage.matrix();

        assembly::diffusion(&mesh, 2.5, &mut matrix).unwrap();

        assert_same_operator(&matrix.as_view(), &Diffusion::new(mesh, 2.5), 1e-13);
    }

    /// Diffusion on tetrahedra: assembled and matrix-free agree.
    #[test]
    fn diffusion_on_tetrahedra_matches_assembly() {
        let (nodes, cells) = unit_cube(2);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 1);
        let mut matrix = storage.matrix();

        assembly::diffusion(&mesh, 0.5, &mut matrix).unwrap();

        assert_same_operator(&matrix.as_view(), &Diffusion::new(mesh, 0.5), 1e-13);
    }

    /// Plane elasticity on triangles: assembled and matrix-free agree.
    #[test]
    fn elasticity_on_triangles_matches_assembly() {
        let (nodes, cells) = unit_square(3);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let material = LinearIsotropic::plane_stress(100.0, 0.3).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 2);
        let mut matrix = storage.matrix();

        assembly::elasticity(&mesh, &material, &mut matrix).unwrap();

        assert_same_operator(&matrix.as_view(), &Elasticity::new(mesh, material), 1e-11);
    }

    /// 3D elasticity on tetrahedra: assembled and matrix-free agree.
    #[test]
    fn elasticity_on_tetrahedra_matches_assembly() {
        let (nodes, cells) = unit_cube(2);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let material = LinearIsotropic::from_young_poisson(100.0, 0.3).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 3);
        let mut matrix = storage.matrix();

        assembly::elasticity(&mesh, &material, &mut matrix).unwrap();

        assert_same_operator(&matrix.as_view(), &Elasticity::new(mesh, material), 1e-11);
    }

    /// The assembled mass matrix sums to the measure of the domain times the density.
    #[test]
    fn mass_matrix_sums_to_the_total_mass() {
        let (nodes, cells) = unit_cube(2);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 1);

        assembly::mass(&mesh, 3.0, &mut storage.matrix()).unwrap();

        assert_close(storage.values.iter().sum(), 3.0, 1e-13);
        assert_close(mesh.measure().unwrap(), 1.0, 1e-14);
    }

    /// Rigid translations are in the null space of the elasticity operator.
    #[test]
    fn rigid_translation_is_in_the_null_space() {
        let (nodes, cells) = unit_cube(2);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let operator = Elasticity::new(
            mesh,
            LinearIsotropic::from_young_poisson(1.0, 0.25).unwrap(),
        );
        let translation: Vec<f64> = (0..operator.dim())
            .map(|dof| [1.0, -2.0, 0.5][dof % 3])
            .collect();
        let mut forces = vec![1.0; operator.dim()];

        operator.apply(&translation, &mut forces, &mut []).unwrap();

        assert!(forces.iter().all(|force| force.abs() < 1e-13));
    }

    /// Operators and assembly reject vectors and matrices of the wrong size.
    #[test]
    fn dimension_mismatch_is_reported() {
        let (nodes, cells) = unit_square(1);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let operator = Diffusion::new(mesh, 1.0);
        let material = LinearIsotropic::plane_stress(1.0, 0.3).unwrap();
        let mut storage = Storage::for_mesh(&cells, nodes.len(), 1);

        assert!(operator.apply(&[0.0; 3], &mut [0.0; 4], &mut []).is_err());
        assert!(operator.diagonal(&mut [0.0; 5]).is_err());
        assert!(assembly::elasticity(&mesh, &material, &mut storage.matrix()).is_err());
    }
}
