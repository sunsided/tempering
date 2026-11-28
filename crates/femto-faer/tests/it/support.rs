//! Meshes, assembled systems and reference solves shared by the tests.

use femto_core::boundary::DofMask;
use femto_core::material::LinearIsotropic;
use femto_core::mesh::MeshView;
use femto_core::operator::{Constrained, LinearOperator};
use femto_solve::csr::{build_pattern, pattern_capacity};
use femto_solve::preconditioner::Preconditioner;
use femto_solve::{ConjugateGradient, Criteria, CsrMut, CsrView, Workspace, assembly};
use temper_core::StopReason;

/// Asserts that two equally long sequences agree entry by entry within `tolerance`.
///
/// # Panics
///
/// Panics if the lengths differ, or with the first pair of entries that is further apart.
#[track_caller]
pub(crate) fn assert_all_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());

    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "entry {index}: {left} differs from {right} by more than {tolerance}"
        );
    }
}

/// Converts a small count to `f64` exactly.
fn real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap())
}

/// A structured triangulation of the unit square with `n` intervals per side: the nodes row
/// by row from the bottom left, and two counter-clockwise triangles per grid square.
pub(crate) fn unit_square(n: usize) -> (Vec<[f64; 2]>, Vec<[u32; 3]>) {
    let side = n + 1;
    let nodes = (0..side * side)
        .map(|k| [real(k % side) / real(n), real(k / side) / real(n)])
        .collect();
    let id = |i: usize, j: usize| u32::try_from(j * side + i).unwrap();
    let cells = (0..n * n)
        .flat_map(|k| {
            let (i, j) = (k % n, k / n);

            [
                [id(i, j), id(i + 1, j), id(i + 1, j + 1)],
                [id(i, j), id(i + 1, j + 1), id(i, j + 1)],
            ]
        })
        .collect();

    (nodes, cells)
}

/// The six vertex orders that split a cube into tetrahedra along its diagonal (Kuhn).
const KUHN_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// A structured tetrahedral mesh of the unit cube with `n` intervals per side, six
/// tetrahedra per grid cube.
pub(crate) fn unit_cube(n: usize) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let side = n + 1;
    let nodes = (0..side * side * side)
        .map(|k| {
            [
                real(k % side) / real(n),
                real(k / side % side) / real(n),
                real(k / (side * side)) / real(n),
            ]
        })
        .collect();
    let id = |corner: [usize; 3]| {
        u32::try_from((corner[2] * side + corner[1]) * side + corner[0]).unwrap()
    };
    let cells = (0..n * n * n)
        .flat_map(|cube| KUHN_ORDERS.map(|order| (cube, order)))
        .map(|(cube, order)| {
            let mut corner = [cube % n, cube / n % n, cube / (n * n)];
            let mut cell = [id(corner); 4];

            for (slot, axis) in order.into_iter().enumerate() {
                corner[axis] += 1;
                cell[slot + 1] = id(corner);
            }

            cell
        })
        .collect();

    (nodes, cells)
}

/// An assembled matrix that owns its CSR storage.
#[derive(Debug, Clone)]
pub(crate) struct Assembled {
    /// Row offsets.
    offsets: Vec<u32>,
    /// Column indices, truncated to the entries in use.
    columns: Vec<u32>,
    /// Values.
    values: Vec<f64>,
}

impl Assembled {
    /// Builds the zero matrix on the pattern of a mesh with `components` degrees of freedom
    /// per node.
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

    /// The diffusion stiffness of a triangle mesh with unit conductivity.
    pub(crate) fn diffusion(nodes: &[[f64; 2]], cells: &[[u32; 3]]) -> Self {
        let mut assembled = Self::for_mesh(cells, nodes.len(), 1);
        let mesh = MeshView::new(nodes, cells).unwrap();
        let mut matrix = CsrMut::new(
            &assembled.offsets,
            &assembled.columns,
            &mut assembled.values,
        )
        .unwrap();

        assembly::diffusion(&mesh, 1.0, &mut matrix).unwrap();

        assembled
    }

    /// The linear elastic stiffness of a tetrahedral mesh.
    pub(crate) fn elasticity(
        nodes: &[[f64; 3]],
        cells: &[[u32; 4]],
        material: &LinearIsotropic<f64>,
    ) -> Self {
        let mut assembled = Self::for_mesh(cells, nodes.len(), 3);
        let mesh = MeshView::new(nodes, cells).unwrap();
        let mut matrix = CsrMut::new(
            &assembled.offsets,
            &assembled.columns,
            &mut assembled.values,
        )
        .unwrap();

        assembly::elasticity(&mesh, material, &mut matrix).unwrap();

        assembled
    }

    /// Borrows the storage as a read-only matrix.
    pub(crate) fn view(&self) -> CsrView<'_, f64> {
        CsrView::new(&self.offsets, &self.columns, &self.values).unwrap()
    }
}

/// Turns a load vector into the right-hand side of the constrained system, with the
/// constrained degrees of freedom set to `prescribed`.
pub(crate) fn constrained_rhs(
    matrix: &CsrView<'_, f64>,
    mask: DofMask<'_>,
    prescribed: &[f64],
    load: &[f64],
) -> Vec<f64> {
    let operator = Constrained::new(matrix, mask).unwrap();
    let mut scratch = vec![0.0; operator.rhs_scratch_len::<f64>()];
    let mut rhs = load.to_vec();

    operator
        .constrain_rhs(prescribed, &mut rhs, &mut scratch)
        .unwrap();

    rhs
}

/// Solves with conjugate gradients to a relative residual of `1e-13` and returns the
/// solution.
///
/// # Panics
///
/// Panics if the solve does not converge.
pub(crate) fn solve_cg<A, M>(operator: &A, preconditioner: &M, rhs: &[f64]) -> Vec<f64>
where
    A: LinearOperator<f64>,
    M: Preconditioner<f64>,
{
    let len = Workspace::<f64>::required_len(operator.dim(), true, operator.scratch_len());
    let mut buffer = vec![0.0; len];
    let mut workspace = Workspace::for_solve(&mut buffer, operator, preconditioner).unwrap();
    let mut solver = ConjugateGradient::new(Criteria::relative(1e-13)).unwrap();
    let mut x = vec![0.0; operator.dim()];

    let stop = solver
        .solve(operator, preconditioner, rhs, &mut x, &mut workspace)
        .unwrap();

    assert_eq!(stop, StopReason::Converged);

    x
}

/// Applies an operator to `x` and returns the product.
pub(crate) fn apply(operator: &impl LinearOperator<f64>, x: &[f64]) -> Vec<f64> {
    let mut scratch = vec![0.0; operator.scratch_len()];
    let mut product = vec![0.0; operator.dim()];

    operator.apply(x, &mut product, &mut scratch).unwrap();

    product
}
