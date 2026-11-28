//! Element quantities with several components per node, flattened to one index.
//!
//! `femto` keeps a vector element matrix as blocks, `[a][b][i][j]` coupling component `i`
//! of node `a` with component `j` of node `b`, and nodal values as one row per node. Linear
//! algebra wants one index per degree of freedom: `node * components + component`.

use nalgebra::{SMatrix, SVector, Scalar};

/// Evaluated when a flattening function is instantiated: fails the build unless the
/// flattened dimension `M` equals nodes times components.
struct Flattened<const N: usize, const K: usize, const M: usize>;

impl<const N: usize, const K: usize, const M: usize> Flattened<N, K, M> {
    /// The check itself. Referring to it forces the evaluation.
    const CHECK: () = assert!(
        M == N * K,
        "the flattened dimension must be the number of nodes times the components per node"
    );
}

/// Flattens a block element matrix into a square matrix of dimension `M = N * D`.
///
/// Entry `(a * D + i, b * D + j)` of the result is `blocks[a][b][i][j]`.
///
/// `M` is checked against `N * D` at compile time.
///
/// # Examples
///
/// ```
/// use femto::nalgebra::block_matrix;
/// use nalgebra::SMatrix;
///
/// // Two nodes with two components each; only node 0 couples to node 1.
/// let mut local = [[[[0.0_f64; 2]; 2]; 2]; 2];
/// local[0][1] = [[1.0, 2.0], [3.0, 4.0]];
///
/// let flat: SMatrix<f64, 4, 4> = block_matrix(&local);
///
/// assert_eq!(flat.fixed_view::<2, 2>(0, 2), SMatrix::<f64, 2, 2>::new(1.0, 2.0, 3.0, 4.0));
/// assert_eq!(flat.sum(), 10.0);
/// ```
///
/// A dimension that does not match is rejected by the compiler:
///
/// ```compile_fail
/// use nalgebra::SMatrix;
///
/// let local = [[[[0.0_f64; 2]; 2]; 3]; 3];
/// let flat: SMatrix<f64, 5, 5> = femto::nalgebra::block_matrix(&local);
/// ```
#[must_use]
pub fn block_matrix<S, const D: usize, const N: usize, const M: usize>(
    blocks: &[[[[S; D]; D]; N]; N],
) -> SMatrix<S, M, M>
where
    S: Scalar + Copy,
{
    let () = Flattened::<N, D, M>::CHECK;

    SMatrix::from_fn(|row, col| blocks[row / D][col / D][row % D][col % D])
}

/// Splits a square matrix of dimension `M = N * D` into blocks. The inverse of
/// [`block_matrix`].
///
/// `M` is checked against `N * D` at compile time.
///
/// # Examples
///
/// ```
/// use femto::nalgebra::{block_matrix, blocks};
/// use nalgebra::SMatrix;
///
/// let flat = SMatrix::<f32, 6, 6>::from_fn(|row, col| (row * 6 + col) as f32);
/// let local: [[[[f32; 2]; 2]; 3]; 3] = blocks(&flat);
///
/// assert_eq!(local[2][0][1][1], flat[(5, 1)]);
/// assert_eq!(block_matrix::<_, 2, 3, 6>(&local), flat);
/// ```
#[must_use]
pub fn blocks<S, const D: usize, const N: usize, const M: usize>(
    matrix: &SMatrix<S, M, M>,
) -> [[[[S; D]; D]; N]; N]
where
    S: Scalar + Copy,
{
    let () = Flattened::<N, D, M>::CHECK;
    let entry = |a: usize, b: usize, i: usize, j: usize| matrix[(a * D + i, b * D + j)];

    core::array::from_fn(|a| {
        core::array::from_fn(|b| {
            core::array::from_fn(|i| core::array::from_fn(|j| entry(a, b, i, j)))
        })
    })
}

/// Flattens nodal values, one row of `K` components per node, into a vector of dimension
/// `M = N * K`.
///
/// This is the layout [`MeshView::gather`](crate::mesh::MeshView::gather) returns and
/// the element force kernels write.
///
/// `M` is checked against `N * K` at compile time.
///
/// # Examples
///
/// ```
/// use femto::nalgebra::nodal_vector;
/// use nalgebra::SVector;
///
/// let displacement: SVector<f64, 6> = nodal_vector(&[[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]]);
///
/// assert_eq!(displacement[3], 0.3);
/// ```
#[must_use]
pub fn nodal_vector<S, const K: usize, const N: usize, const M: usize>(
    values: &[[S; K]; N],
) -> SVector<S, M>
where
    S: Scalar + Copy,
{
    let () = Flattened::<N, K, M>::CHECK;

    SVector::from_fn(|dof, _| values[dof / K][dof % K])
}

/// Splits a vector of dimension `M = N * K` into one row of `K` components per node. The
/// inverse of [`nodal_vector`].
///
/// `M` is checked against `N * K` at compile time.
///
/// # Examples
///
/// ```
/// use femto::nalgebra::nodal_values;
/// use nalgebra::SVector;
///
/// let flat = SVector::<i32, 6>::from([1, 2, 3, 4, 5, 6]);
/// let per_node: [[i32; 3]; 2] = nodal_values(&flat);
///
/// assert_eq!(per_node, [[1, 2, 3], [4, 5, 6]]);
/// ```
#[must_use]
pub fn nodal_values<S, const K: usize, const N: usize, const M: usize>(
    vector: &SVector<S, M>,
) -> [[S; K]; N]
where
    S: Scalar + Copy,
{
    let () = Flattened::<N, K, M>::CHECK;

    core::array::from_fn(|node| core::array::from_fn(|component| vector[node * K + component]))
}
