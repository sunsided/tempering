//! Assembles element matrices into a [`CsrMut`].
//!
//! The pattern comes from [`build_pattern`](crate::csr::build_pattern) with one component
//! per node for [`diffusion`] and `D` components for [`elasticity`]. Assembly adds to
//! whatever the matrix holds; call [`CsrMut::clear`] first unless the sum is intended.
//!
//! Every function works with any element the node count selects through
//! [`ElementNodes`]: triangles and tetrahedra, quadrilaterals and hexahedra, and the
//! quadratic cells. The element matrices come from
//! [`femto_core::kernel::integrated`].

use femto_core::element::ElementNodes;
use femto_core::kernel::integrated as kernel;
use femto_core::material::LinearIsotropic;
use femto_core::mesh::MeshView;
use femto_core::{Error, Index, Scalar, ensure_len};

use crate::CsrMut;

/// Adds the diffusion stiffness of every cell of `mesh` to `matrix`.
///
/// `conductivity` is the isotropic coefficient, the same for all cells.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if the matrix does not have one row per node,
/// [`Error::DegenerateElement`] for a degenerate cell, [`Error::InvertedElement`] for
/// one that folds over at a quadrature point, and [`Error::InvalidStructure`] if
/// the pattern lacks an entry the mesh needs. The matrix may be partially assembled when an
/// error is returned.
pub fn diffusion<S, I, J, const D: usize, const N: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    conductivity: S,
    matrix: &mut CsrMut<'_, S, J>,
) -> Result<(), Error>
where
    S: Scalar,
    I: Index,
    J: Index,
    [[S; D]; N]: ElementNodes<S, D, N>,
{
    ensure_len(mesh.node_count(), matrix.rows())?;

    let mut local = [[S::ZERO; N]; N];

    for cell in 0..mesh.cell_count() {
        kernel::diffusion::stiffness(&mesh.element(cell)?, conductivity, &mut local)?;
        scatter_scalar(&mesh.cell_nodes(cell), &local, matrix)?;
    }

    Ok(())
}

/// Adds the consistent mass matrix of every cell of `mesh` to `matrix`.
///
/// # Errors
///
/// The same as [`diffusion`].
pub fn mass<S, I, J, const D: usize, const N: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    density: S,
    matrix: &mut CsrMut<'_, S, J>,
) -> Result<(), Error>
where
    S: Scalar,
    I: Index,
    J: Index,
    [[S; D]; N]: ElementNodes<S, D, N>,
{
    ensure_len(mesh.node_count(), matrix.rows())?;

    let mut local = [[S::ZERO; N]; N];

    for cell in 0..mesh.cell_count() {
        kernel::mass::consistent(&mesh.element(cell)?, density, &mut local)?;
        scatter_scalar(&mesh.cell_nodes(cell), &local, matrix)?;
    }

    Ok(())
}

/// Adds the linear elastic stiffness of every cell of `mesh` to `matrix`.
///
/// The matrix has `D` rows per node, numbered `node * D + component`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if the matrix does not have `D` rows per node,
/// [`Error::DegenerateElement`] for a degenerate cell, [`Error::InvertedElement`] for
/// one that folds over at a quadrature point, and [`Error::InvalidStructure`] if
/// the pattern lacks an entry the mesh needs. The matrix may be partially assembled when an
/// error is returned.
pub fn elasticity<S, I, J, const D: usize, const N: usize>(
    mesh: &MeshView<'_, S, I, D, N>,
    material: &LinearIsotropic<S>,
    matrix: &mut CsrMut<'_, S, J>,
) -> Result<(), Error>
where
    S: Scalar,
    I: Index,
    J: Index,
    [[S; D]; N]: ElementNodes<S, D, N>,
{
    ensure_len(mesh.node_count() * D, matrix.rows())?;

    let mut local = [[[[S::ZERO; D]; D]; N]; N];

    for cell in 0..mesh.cell_count() {
        kernel::elasticity::stiffness(&mesh.element(cell)?, material, &mut local)?;
        scatter_blocks(&mesh.cell_nodes(cell), &local, matrix)?;
    }

    Ok(())
}

/// Adds a scalar element matrix to the rows and columns of its nodes.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if the pattern lacks one of the entries.
pub fn scatter_scalar<S: Scalar, J: Index, const N: usize>(
    nodes: &[usize; N],
    local: &[[S; N]; N],
    matrix: &mut CsrMut<'_, S, J>,
) -> Result<(), Error> {
    for (&row, values) in nodes.iter().zip(local) {
        for (&col, &value) in nodes.iter().zip(values) {
            matrix.add(row, col, value)?;
        }
    }

    Ok(())
}

/// Adds a block element matrix, indexed `[a][b][i][j]`, to the rows `node_a * D + i` and
/// columns `node_b * D + j`.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if the pattern lacks one of the entries.
pub fn scatter_blocks<S: Scalar, J: Index, const D: usize, const N: usize>(
    nodes: &[usize; N],
    local: &[[[[S; D]; D]; N]; N],
    matrix: &mut CsrMut<'_, S, J>,
) -> Result<(), Error> {
    for (&row_node, row_blocks) in nodes.iter().zip(local) {
        for (&col_node, block) in nodes.iter().zip(row_blocks) {
            for (i, block_row) in block.iter().enumerate() {
                for (j, &value) in block_row.iter().enumerate() {
                    matrix.add(row_node * D + i, col_node * D + j, value)?;
                }
            }
        }
    }

    Ok(())
}
