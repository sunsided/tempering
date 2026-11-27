//! Helpers shared by the unit tests of this crate.

extern crate std;

use std::vec::Vec;

use temper_fem_core::Error;
use temper_fem_core::operator::LinearOperator;

use crate::Diagonal;

/// Asserts that two numbers differ by at most `tolerance`.
///
/// # Panics
///
/// Panics with both values if they are further apart or either is NaN.
#[track_caller]
pub(crate) fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    let distance = (actual - expected).abs();

    assert!(
        distance <= tolerance,
        "{actual} differs from {expected} by {distance}, more than {tolerance}"
    );
}

/// Asserts that two equally long sequences agree entry by entry within `tolerance`.
///
/// # Panics
///
/// Panics if the lengths differ or any pair of entries is further apart.
#[track_caller]
pub(crate) fn assert_all_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());

    for (&left, &right) in actual.iter().zip(expected) {
        assert_close(left, right, tolerance);
    }
}

/// A dense square matrix, stored row by row, for reference computations.
#[derive(Debug, Clone)]
pub(crate) struct Dense {
    /// Number of rows and columns.
    pub(crate) dim: usize,
    /// Entries, row-major: entry `(i, j)` is at `i * dim + j`.
    pub(crate) entries: Vec<f64>,
}

impl Dense {
    /// Creates the matrix whose entry `(i, j)` is `entry(i, j)`.
    pub(crate) fn from_fn(dim: usize, entry: impl Fn(usize, usize) -> f64) -> Self {
        let entries = (0..dim * dim).map(|k| entry(k / dim, k % dim)).collect();

        Self { dim, entries }
    }

    /// Records the matrix of any operator by applying it to the unit vectors.
    pub(crate) fn from_operator(operator: &impl LinearOperator<f64>) -> Self {
        let dim = operator.dim();
        let mut scratch = std::vec![0.0; operator.scratch_len()];
        let mut column = std::vec![0.0; dim];
        let mut entries = std::vec![0.0; dim * dim];

        for j in 0..dim {
            let mut unit = std::vec![0.0; dim];
            unit[j] = 1.0;
            operator.apply(&unit, &mut column, &mut scratch).unwrap();

            for (i, &value) in column.iter().enumerate() {
                entries[i * dim + j] = value;
            }
        }

        Self { dim, entries }
    }

    /// Returns entry `(i, j)`.
    pub(crate) fn get(&self, i: usize, j: usize) -> f64 {
        self.entries[i * self.dim + j]
    }

    /// Solves `A x = rhs` by Gaussian elimination with partial pivoting.
    ///
    /// # Panics
    ///
    /// Panics if the matrix is singular to working precision.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.dim;
        let mut a = self.entries.clone();
        let mut x = rhs.to_vec();

        for k in 0..n {
            let pivot = (k..n)
                .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
                .unwrap();
            assert!(a[pivot * n + k].abs() > 1e-300, "matrix is singular");

            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }

            x.swap(k, pivot);

            for i in k + 1..n {
                let factor = a[i * n + k] / a[k * n + k];

                for j in k..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }

                x[i] -= factor * x[k];
            }
        }

        for k in (0..n).rev() {
            let tail: f64 = (k + 1..n).map(|j| a[k * n + j] * x[j]).sum();
            x[k] = (x[k] - tail) / a[k * n + k];
        }

        x
    }
}

impl LinearOperator<f64> for Dense {
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply(&self, x: &[f64], out: &mut [f64], _: &mut [f64]) -> Result<(), Error> {
        for (i, entry) in out.iter_mut().enumerate() {
            *entry = (0..self.dim).map(|j| self.get(i, j) * x[j]).sum();
        }

        Ok(())
    }
}

impl Diagonal<f64> for Dense {
    fn diagonal(&self, out: &mut [f64]) -> Result<(), Error> {
        for (i, entry) in out.iter_mut().enumerate() {
            *entry = self.get(i, i);
        }

        Ok(())
    }
}

/// A structured triangulation of the unit square with `n` intervals per side.
///
/// Returns the node coordinates, row by row from the bottom left, and two counter-clockwise
/// triangles per grid square.
pub(crate) fn unit_square(n: usize) -> (Vec<[f64; 2]>, Vec<[u32; 3]>) {
    let side = n + 1;
    let coordinate = |index: usize| {
        f64::from(u32::try_from(index).unwrap()) / f64::from(u32::try_from(n).unwrap())
    };
    let nodes = (0..side * side)
        .map(|k| [coordinate(k % side), coordinate(k / side)])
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

/// A structured tetrahedral mesh of the unit cube with `n` intervals per side, six
/// tetrahedra per grid cube (the Kuhn subdivision).
pub(crate) fn unit_cube(n: usize) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let side = n + 1;
    let coordinate = |index: usize| {
        f64::from(u32::try_from(index).unwrap()) / f64::from(u32::try_from(n).unwrap())
    };
    let nodes = (0..side * side * side)
        .map(|k| {
            [
                coordinate(k % side),
                coordinate(k / side % side),
                coordinate(k / (side * side)),
            ]
        })
        .collect();
    let id = |i: usize, j: usize, k: usize| u32::try_from((k * side + j) * side + i).unwrap();
    let mut cells = Vec::new();

    for cube in 0..n * n * n {
        let (i, j, k) = (cube % n, cube / n % n, cube / (n * n));

        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut corner = [i, j, k];
            let mut cell = [id(i, j, k); 4];

            for (slot, axis) in order.into_iter().enumerate() {
                corner[axis] += 1;
                cell[slot + 1] = id(corner[0], corner[1], corner[2]);
            }

            cells.push(cell);
        }
    }

    (nodes, cells)
}
