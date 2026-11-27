//! The solve pipeline shared by all validation problems.
//!
//! ```mermaid
//! flowchart LR
//!     O[operator: CSR or matrix-free] --> C[Constrained with DofMask]
//!     L[load vector] --> R[constrain_rhs with prescribed values]
//!     C --> R
//!     C --> J[Jacobi]
//!     R --> S[ConjugateGradient]
//!     J --> S
//!     S --> X[solution and residual statistics]
//! ```

use alloc::vec;
use alloc::vec::Vec;

use temper_core::StopReason;
use temper_fem_core::Error;
use temper_fem_core::boundary::DofMask;
use temper_fem_core::element::SimplexVertices;
use temper_fem_core::material::LinearIsotropic;
use temper_fem_core::mesh::MeshView;
use temper_fem_core::operator::Constrained;
use temper_fem_solve::csr::{build_pattern, pattern_capacity};
use temper_fem_solve::preconditioner::Jacobi;
use temper_fem_solve::{
    ConjugateGradient, Criteria, CsrMut, CsrView, Diagonal, ResidualStats, Workspace, assembly,
};

/// The result of a linear solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// The solution vector, prescribed values included.
    pub values: Vec<f64>,
    /// Residual statistics of the conjugate gradient solve.
    pub stats: ResidualStats<f64>,
}

/// Solves `A x = load` with `x` equal to `prescribed` wherever `constrained` is `true`,
/// using Jacobi-preconditioned conjugate gradients.
///
/// # Errors
///
/// Returns any error of the operator, the preconditioner or the solver, and
/// [`Error::NotPositiveDefinite`] if the solve stops without meeting `tolerance`, a
/// relative residual, within one iteration per unknown plus one hundred.
pub fn solve_dirichlet<A: Diagonal<f64>>(
    operator: A,
    constrained: &[bool],
    prescribed: &[f64],
    mut load: Vec<f64>,
    tolerance: f64,
) -> Result<Solution, Error> {
    let operator = Constrained::new(operator, DofMask::new(constrained))?;
    let dim = load.len();
    let mut scratch = vec![0.0; operator.rhs_scratch_len()];
    operator.constrain_rhs(prescribed, &mut load, &mut scratch)?;

    let mut diagonal = vec![0.0; dim];
    let jacobi = Jacobi::new(&operator, &mut diagonal)?;
    let mut buffer = vec![0.0; 5 * dim];
    let mut workspace = Workspace::for_solve(&mut buffer, &operator, &jacobi)?;
    let limit = u32::try_from(dim).unwrap_or(u32::MAX).saturating_add(100);
    let mut solver =
        ConjugateGradient::new(Criteria::relative(tolerance).with_max_iterations(limit))?;
    let mut values = vec![0.0; dim];
    operator.mask().impose(prescribed, &mut values)?;

    match solver.solve(&operator, &jacobi, &load, &mut values, &mut workspace)? {
        StopReason::Converged => Ok(Solution {
            values,
            stats: *solver.stats(),
        }),
        _ => Err(Error::NotPositiveDefinite),
    }
}

/// Owned storage of an assembled sparse matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Assembled {
    /// Row offsets.
    offsets: Vec<u32>,
    /// Column indices of the stored entries.
    columns: Vec<u32>,
    /// The stored entries.
    values: Vec<f64>,
}

impl Assembled {
    /// Builds the zero matrix with the pattern of `mesh` and `components` degrees of
    /// freedom per node.
    fn with_pattern<const D: usize, const N: usize>(
        mesh: &MeshView<'_, f64, u32, D, N>,
        components: usize,
    ) -> Result<Self, Error> {
        let mut offsets = vec![0; mesh.node_count() * components + 1];
        let mut columns = vec![0; pattern_capacity::<N>(mesh.cell_count(), components)];
        let nnz = build_pattern(
            mesh.cells(),
            mesh.node_count(),
            components,
            &mut offsets,
            &mut columns,
        )?;
        columns.truncate(nnz);

        Ok(Self {
            offsets,
            columns,
            values: vec![0.0; nnz],
        })
    }

    /// Assembles the diffusion operator with unit conductivity.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the mesh contains a degenerate cell.
    pub fn diffusion<const D: usize, const N: usize>(
        mesh: &MeshView<'_, f64, u32, D, N>,
    ) -> Result<Self, Error>
    where
        [[f64; D]; N]: SimplexVertices<f64, D, N>,
    {
        let mut matrix = Self::with_pattern(mesh, 1)?;
        assembly::diffusion(mesh, 1.0, &mut matrix.as_mut()?)?;

        Ok(matrix)
    }

    /// Assembles the linear elasticity operator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the mesh contains a degenerate cell.
    pub fn elasticity<const D: usize, const N: usize>(
        mesh: &MeshView<'_, f64, u32, D, N>,
        material: &LinearIsotropic<f64>,
    ) -> Result<Self, Error>
    where
        [[f64; D]; N]: SimplexVertices<f64, D, N>,
    {
        let mut matrix = Self::with_pattern(mesh, D)?;
        assembly::elasticity(mesh, material, &mut matrix.as_mut()?)?;

        Ok(matrix)
    }

    /// Borrows the storage as a writable matrix.
    fn as_mut(&mut self) -> Result<CsrMut<'_, f64>, Error> {
        CsrMut::new(&self.offsets, &self.columns, &mut self.values)
    }

    /// Borrows the storage as a read-only matrix.
    ///
    /// # Panics
    ///
    /// Panics if the structure is invalid, which cannot happen for a matrix built by this
    /// type.
    #[must_use]
    pub fn view(&self) -> CsrView<'_, f64> {
        CsrView::new(&self.offsets, &self.columns, &self.values)
            .expect("the pattern was built by build_pattern")
    }

    /// Number of stored entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
}
