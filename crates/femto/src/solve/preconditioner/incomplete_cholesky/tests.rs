//! Tests of the IC(0) factorization against dense references and in conjugate gradients.

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::Error;
use crate::boundary::DofMask;
use crate::mesh::MeshView;
use crate::operator::Constrained;

use super::IncompleteCholesky;
use crate::solve::csr::{build_pattern, pattern_capacity};
use crate::solve::preconditioner::{Jacobi, Preconditioner};
use crate::solve::testing::{Dense, assert_all_close, unit_square};
use crate::solve::{ConjugateGradient, Criteria, CsrMut, CsrView, Workspace, assembly};

/// Owned CSR storage for the tests.
struct Matrix {
    /// Row offsets.
    offsets: Vec<u32>,
    /// Column indices.
    columns: Vec<u32>,
    /// Values.
    values: Vec<f64>,
}

impl Matrix {
    /// The diffusion matrix of an `n x n` triangulated unit square.
    fn laplacian(n: usize) -> Self {
        let (nodes, cells) = unit_square(n);
        let mesh = MeshView::new(&nodes, &cells).unwrap();
        let mut offsets = vec![0; nodes.len() + 1];
        let mut columns = vec![0; pattern_capacity::<3>(cells.len(), 1)];
        let nnz = build_pattern(&cells, nodes.len(), 1, &mut offsets, &mut columns).unwrap();
        columns.truncate(nnz);
        let mut values = vec![0.0; nnz];
        assembly::diffusion(
            &mesh,
            1.0,
            &mut CsrMut::new(&offsets, &columns, &mut values).unwrap(),
        )
        .unwrap();

        Self {
            offsets,
            columns,
            values,
        }
    }

    /// Borrows the matrix.
    fn view(&self) -> CsrView<'_, f64> {
        CsrView::new(&self.offsets, &self.columns, &self.values).unwrap()
    }
}

/// The flags of the boundary nodes of an `n x n` unit square grid.
fn boundary(n: usize) -> Vec<bool> {
    (0..(n + 1) * (n + 1))
        .map(|k| {
            let (i, j) = (k % (n + 1), k / (n + 1));
            i == 0 || j == 0 || i == n || j == n
        })
        .collect()
}

/// Returns the CG iterations to a relative residual of `1e-10` with preconditioner `m`.
fn iterations(operator: &Constrained<'_, CsrView<'_, f64>>, m: &impl Preconditioner<f64>) -> u32 {
    let dim = crate::solve::LinearOperator::dim(operator);
    let rhs = vec![1.0; dim];
    let mut x = vec![0.0; dim];
    let mut buffer = vec![0.0; 5 * dim];
    let mut workspace = Workspace::for_solve(&mut buffer, operator, m).unwrap();
    let mut solver = ConjugateGradient::new(Criteria::relative(1e-10)).unwrap();

    solver
        .solve(operator, m, &rhs, &mut x, &mut workspace)
        .unwrap();

    solver.stats().iterations
}

/// On a tridiagonal matrix IC(0) is the complete factorization: applying it solves.
#[test]
fn tridiagonal_factor_is_exact() {
    let offsets = [0_u32, 2, 5, 8, 10];
    let columns = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    let values = [4.0, -1.0, -1.0, 4.0, -2.0, -2.0, 5.0, 1.0, 1.0, 3.0];
    let matrix = CsrView::new(&offsets, &columns, &values).unwrap();
    let dense = Dense::from_fn(4, |i, j| matrix.get(i, j).unwrap_or(0.0));
    let mut storage = [0.0; 10];
    let factor = IncompleteCholesky::new(&matrix, &mut storage).unwrap();
    let rhs = [1.0, -2.0, 0.5, 3.0];
    let mut x = [0.0; 4];

    factor.apply(&rhs, &mut x).unwrap();

    assert_all_close(&x, &dense.solve(&rhs), 1e-14);
}

/// On the Laplacian of a triangulated square with a Dirichlet mask, IC(0) needs at most two
/// thirds of the conjugate gradient iterations of Jacobi (19 against 30 on 16 x 16).
#[test]
fn ic_beats_jacobi_on_the_laplacian() {
    let n = 16;
    let matrix = Matrix::laplacian(n);
    let flags = boundary(n);
    let operator = Constrained::new(matrix.view(), DofMask::new(&flags)).unwrap();
    let mut diagonal = vec![0.0; flags.len()];
    let jacobi = Jacobi::new(&operator, &mut diagonal).unwrap();
    let mut storage = vec![0.0; matrix.values.len()];
    let ic =
        IncompleteCholesky::with_options(&matrix.view(), Some(&operator.mask()), 0.0, &mut storage)
            .unwrap();

    let (with_jacobi, with_ic) = (iterations(&operator, &jacobi), iterations(&operator, &ic));

    assert!(
        3 * with_ic <= 2 * with_jacobi,
        "IC(0) took {with_ic} iterations, Jacobi {with_jacobi}"
    );
}

/// The masked factor equals the factor of the explicitly constrained matrix.
#[test]
fn mask_matches_the_constrained_matrix() {
    let n = 4;
    let matrix = Matrix::laplacian(n);
    let flags = boundary(n);
    let mask = DofMask::new(&flags);
    let constrained_values: Vec<f64> = (0..flags.len())
        .flat_map(|row| {
            let view = matrix.view();
            let (columns, values) = view.row(row);
            columns
                .iter()
                .zip(values)
                .map(|(&column, &value)| {
                    let column = column as usize;
                    if row == column && flags[row] {
                        1.0
                    } else if flags[row] || flags[column] {
                        0.0
                    } else {
                        value
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let explicit = CsrView::new(&matrix.offsets, &matrix.columns, &constrained_values).unwrap();
    let mut masked_storage = vec![0.0; matrix.values.len()];
    let mut explicit_storage = vec![0.0; matrix.values.len()];
    let view = matrix.view();
    let masked =
        IncompleteCholesky::with_options(&view, Some(&mask), 0.0, &mut masked_storage).unwrap();
    let reference = IncompleteCholesky::new(&explicit, &mut explicit_storage).unwrap();
    let rhs: Vec<f64> = (0..flags.len())
        .map(|k| f64::from(u8::try_from(k % 7).unwrap()))
        .collect();
    let mut left = vec![0.0; rhs.len()];
    let mut right = vec![0.0; rhs.len()];

    masked.apply(&rhs, &mut left).unwrap();
    reference.apply(&rhs, &mut right).unwrap();

    assert_all_close(&left, &right, 1e-14);
}

/// An indefinite matrix breaks down; a missing diagonal, a short buffer and a negative
/// shift are reported.
#[test]
fn invalid_inputs_are_reported() {
    let offsets = [0_u32, 2, 4];
    let columns = [0, 1, 0, 1];
    let indefinite = [1.0, 2.0, 2.0, 1.0];
    let matrix = CsrView::new(&offsets, &columns, &indefinite).unwrap();
    let no_diagonal = CsrView::new(&[0_u32, 1, 2], &[1, 0], &[1.0, 1.0]).unwrap();
    let mut storage = [0.0; 4];

    assert_eq!(
        IncompleteCholesky::new(&matrix, &mut storage).err(),
        Some(Error::NotPositiveDefinite)
    );
    assert_eq!(
        IncompleteCholesky::new(&no_diagonal, &mut storage[..2]).err(),
        Some(Error::InvalidStructure)
    );
    assert!(IncompleteCholesky::new(&matrix, &mut storage[..3]).is_err());
    assert!(IncompleteCholesky::with_options(&matrix, None, -1.0, &mut storage).is_err());
}

/// A shift rescues a factorization that breaks down.
#[test]
fn shift_rescues_a_breakdown() {
    let offsets = [0_u32, 2, 4];
    let columns = [0, 1, 0, 1];
    let values = [1.0, 1.2, 1.2, 1.0];
    let matrix = CsrView::new(&offsets, &columns, &values).unwrap();
    let mut storage = [0.0; 4];

    assert!(IncompleteCholesky::new(&matrix, &mut storage).is_err());
    assert!(IncompleteCholesky::with_options(&matrix, None, 0.5, &mut storage).is_ok());
}

/// A factor stored as plain values and handed back through `from_factor` preconditions
/// exactly like the original; a factor with a bad pivot or the wrong length is refused.
#[test]
fn a_stored_factor_is_reused() {
    let matrix = Matrix::laplacian(6);
    let view = matrix.view();
    let mut storage = vec![0.0; view.nnz()];
    let original = IncompleteCholesky::new(&view, &mut storage).unwrap();
    let saved = original.factor().to_vec();
    let restored = IncompleteCholesky::from_factor(&view, &saved).unwrap();
    let rhs: Vec<f64> = (0..view.rows())
        .map(|i| f64::from(u32::try_from(i).unwrap()))
        .collect();
    let (mut first, mut second) = (vec![0.0; rhs.len()], vec![0.0; rhs.len()]);

    original.apply(&rhs, &mut first).unwrap();
    restored.apply(&rhs, &mut second).unwrap();

    assert_eq!(first, second);

    let mut broken = saved.clone();
    let diagonal = view
        .range(0)
        .find(|&position| view.columns()[position] == 0)
        .unwrap();
    broken[diagonal] = -1.0;

    assert_eq!(
        IncompleteCholesky::from_factor(&view, &broken).err(),
        Some(Error::NotPositiveDefinite)
    );
    assert!(IncompleteCholesky::from_factor(&view, &saved[1..]).is_err());
}
