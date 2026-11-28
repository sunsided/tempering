//! The elastic energy of a tetrahedral mesh and its derivatives.

use crate::element::{AffineCell, LinearSimplex, Tet4};
use crate::mesh::MeshView;
use crate::operator::{JacobianAction, ResidualOperator};
use crate::{Error, Index, Scalar, ensure_len};

use crate::dynamics::Objective;
use crate::dynamics::material::Hyperelastic;
use crate::dynamics::tensor::{self, Mat3};

/// A deformable solid: a rest mesh of [`Tet4`] cells and a hyperelastic material.
///
/// The unknown is the vector of current node positions, three entries per node in the
/// order `node * 3 + axis`. In each cell the deformation gradient `F` is constant; the
/// body's energy is the sum of `rest volume * Psi(F)` over the cells.
///
/// | Trait | Meaning |
/// |---|---|
/// | [`Objective::value`] | the stored elastic energy |
/// | [`ResidualOperator::residual`] | its gradient: the internal force on every node, with the sign of `dE/dx` |
/// | [`JacobianAction::apply_jacobian`] | the tangent stiffness applied to a direction |
///
/// Everything is evaluated element by element from the borrowed [`MeshView`]; no matrix and
/// no per-element cache is stored. One call is one sweep over the cells.
#[derive(Debug, Clone, Copy)]
pub struct ElasticBody<'a, S, I, M> {
    /// The undeformed mesh.
    rest: MeshView<'a, S, I, 3, 4>,
    /// The material, the same for all cells.
    material: M,
}

/// One cell in its deformed state.
struct DeformedCell<S> {
    /// The cell in the rest configuration.
    rest: Tet4<S>,
    /// The deformation gradient.
    gradient: Mat3<S>,
}

impl<'a, S: Scalar, I: Index, M: Hyperelastic<S>> ElasticBody<'a, S, I, M> {
    /// Creates the body from its rest mesh and material.
    #[must_use]
    pub const fn new(rest: MeshView<'a, S, I, 3, 4>, material: M) -> Self {
        Self { rest, material }
    }

    /// The rest mesh.
    #[must_use]
    pub const fn rest(&self) -> MeshView<'a, S, I, 3, 4> {
        self.rest
    }

    /// Builds the rest cell with index `cell` and its deformation gradient for the current
    /// `positions`.
    fn deformed(&self, cell: usize, positions: &[S]) -> Result<DeformedCell<S>, Error> {
        let rest = Tet4::new(self.rest.vertices(cell))?;
        let gradient = rest.vector_gradient(&self.rest.gather::<3>(cell, positions)?);

        Ok(DeformedCell { rest, gradient })
    }

    /// Adds `volume * stress * shape gradient` of every node of a cell to `out`.
    fn scatter_stress(
        &self,
        cell: usize,
        deformed: &DeformedCell<S>,
        stress: &Mat3<S>,
        out: &mut [S],
    ) -> Result<(), Error> {
        let volume = deformed.rest.measure();
        let forces = deformed
            .rest
            .gradients()
            .map(|gradient| tensor::mul_vec(stress, &gradient).map(|component| volume * component));

        self.rest.scatter_add(cell, &forces, out)
    }

    /// Returns the smallest determinant of the deformation gradient over all cells: the
    /// smallest ratio of deformed to rest volume.
    ///
    /// A value of zero or below means that at least one cell is flattened or inverted.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `positions` does not have three entries per
    /// node and [`Error::DegenerateElement`] if a rest cell is degenerate.
    pub fn min_volume_ratio(&self, positions: &[S]) -> Result<S, Error> {
        let mut smallest: Option<S> = None;

        for cell in 0..self.rest.cell_count() {
            let ratio = tensor::determinant(&self.deformed(cell, positions)?.gradient);

            if smallest.is_none_or(|current| ratio < current) {
                smallest = Some(ratio);
            }
        }

        Ok(smallest.unwrap_or(S::ONE))
    }
}

impl<S: Scalar, I: Index, M: Hyperelastic<S>> ResidualOperator<S> for ElasticBody<'_, S, I, M> {
    fn dim(&self) -> usize {
        self.rest.node_count() * 3
    }

    /// Fails with [`Error::InvertedElement`] if the material cannot evaluate a cell and
    /// with [`Error::DegenerateElement`] if a rest cell is degenerate.
    fn residual(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        for cell in 0..self.rest.cell_count() {
            let deformed = self.deformed(cell, x)?;
            let stress = self.material.first_piola(&deformed.gradient)?;
            self.scatter_stress(cell, &deformed, &stress, out)?;
        }

        Ok(())
    }
}

impl<S: Scalar, I: Index, M: Hyperelastic<S>> JacobianAction<S> for ElasticBody<'_, S, I, M> {
    fn apply_jacobian(
        &self,
        x: &[S],
        direction: &[S],
        out: &mut [S],
        _scratch: &mut [S],
    ) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), direction.len())?;
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        for cell in 0..self.rest.cell_count() {
            let deformed = self.deformed(cell, x)?;
            let change = deformed
                .rest
                .vector_gradient(&self.rest.gather::<3>(cell, direction)?);
            let stress_change = self
                .material
                .first_piola_differential(&deformed.gradient, &change)?;
            self.scatter_stress(cell, &deformed, &stress_change, out)?;
        }

        Ok(())
    }
}

impl<S: Scalar, I: Index, M: Hyperelastic<S>> Objective<S> for ElasticBody<'_, S, I, M> {
    fn value(&self, x: &[S], _scratch: &mut [S]) -> Result<S, Error> {
        ensure_len(self.dim(), x.len())?;

        let mut energy = S::ZERO;

        for cell in 0..self.rest.cell_count() {
            let deformed = self.deformed(cell, x)?;
            energy += deformed.rest.measure() * self.material.energy_density(&deformed.gradient)?;
        }

        Ok(energy)
    }

    /// For every node of every cell the tangent is applied to the three unit displacements
    /// of that node: twelve stress differentials per cell, where a tangent application
    /// needs one. It is still a single sweep over the cells and is budgeted as one.
    fn hessian_diagonal(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), out.len())?;
        out.fill(S::ZERO);

        for cell in 0..self.rest.cell_count() {
            let deformed = self.deformed(cell, x)?;
            let volume = deformed.rest.measure();
            let mut diagonal = [[S::ZERO; 3]; 4];

            for (entries, shape) in diagonal.iter_mut().zip(deformed.rest.gradients()) {
                for (axis, entry) in entries.iter_mut().enumerate() {
                    let mut change = [[S::ZERO; 3]; 3];
                    change[axis] = *shape;
                    let stress = self
                        .material
                        .first_piola_differential(&deformed.gradient, &change)?;
                    *entry = volume * tensor::mul_vec(&stress, shape)[axis];
                }
            }

            self.rest.scatter_add(cell, &diagonal, out)?;
        }

        Ok(())
    }
}

/// Writes the lumped mass of every degree of freedom of a tetrahedral mesh into `out`.
///
/// Each node receives a quarter of the mass of every cell it belongs to, repeated for its
/// three axes.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `out` does not have three entries per node and
/// [`Error::DegenerateElement`] if a cell is degenerate.
pub fn lumped_mass<S: Scalar, I: Index>(
    mesh: &MeshView<'_, S, I, 3, 4>,
    density: S,
    out: &mut [S],
) -> Result<(), Error> {
    ensure_len(mesh.node_count() * 3, out.len())?;
    out.fill(S::ZERO);

    for cell in 0..mesh.cell_count() {
        let share = density * mesh.cell(cell)?.measure() * S::from_f64(0.25);
        mesh.scatter_add(cell, &[[share; 3]; 4], out)?;
    }

    Ok(())
}

/// Writes the weight of every degree of freedom, lumped mass times `acceleration`, into
/// `out`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `out` and `mass` differ in length.
pub fn gravity_load<S: Scalar>(
    mass: &[S],
    acceleration: [S; 3],
    out: &mut [S],
) -> Result<(), Error> {
    ensure_len(mass.len(), out.len())?;

    for (index, (entry, &node_mass)) in out.iter_mut().zip(mass).enumerate() {
        *entry = node_mass * acceleration[index % 3];
    }

    Ok(())
}

#[cfg(test)]
mod tests;
