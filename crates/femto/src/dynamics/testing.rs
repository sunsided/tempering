//! Helpers shared by the unit tests of this crate.

extern crate std;

use std::vec::Vec;

use crate::operator::{JacobianAction, ResidualOperator};
use crate::{Error, ensure_len};

use crate::dynamics::Objective;
use crate::dynamics::tensor::{self, Mat3};

/// An objective that is a sum of the same scalar function of every unknown.
///
/// Simple enough to solve by hand, which makes the solvers' results checkable.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Separable {
    /// Number of unknowns.
    pub(crate) dim: usize,
    /// The scalar function, `None` where it is undefined.
    pub(crate) value: fn(f64) -> Option<f64>,
    /// Its first derivative.
    pub(crate) slope: fn(f64) -> f64,
    /// Its second derivative.
    pub(crate) curvature: fn(f64) -> f64,
}

impl ResidualOperator<f64> for Separable {
    fn dim(&self) -> usize {
        self.dim
    }

    fn residual(&self, x: &[f64], out: &mut [f64], _scratch: &mut [f64]) -> Result<(), Error> {
        ensure_len(self.dim, x.len())?;
        ensure_len(self.dim, out.len())?;

        for (entry, &position) in out.iter_mut().zip(x) {
            *entry = (self.slope)(position);
        }

        Ok(())
    }
}

impl JacobianAction<f64> for Separable {
    fn apply_jacobian(
        &self,
        x: &[f64],
        direction: &[f64],
        out: &mut [f64],
        _scratch: &mut [f64],
    ) -> Result<(), Error> {
        ensure_len(self.dim, x.len())?;

        for ((entry, &position), &change) in out.iter_mut().zip(x).zip(direction) {
            *entry = (self.curvature)(position) * change;
        }

        Ok(())
    }
}

impl Objective<f64> for Separable {
    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> Result<f64, Error> {
        x.iter().try_fold(0.0, |sum, &position| {
            (self.value)(position)
                .map(|term| sum + term)
                .ok_or(Error::InvertedElement)
        })
    }

    fn hessian_diagonal(
        &self,
        x: &[f64],
        out: &mut [f64],
        _scratch: &mut [f64],
    ) -> Result<(), Error> {
        ensure_len(self.dim, x.len())?;

        for (entry, &position) in out.iter_mut().zip(x) {
            *entry = (self.curvature)(position);
        }

        Ok(())
    }
}

/// A linear spring of stiffness `STIFFNESS` on every unknown: `STIFFNESS / 2 * x^2`.
pub(crate) const fn springs(dim: usize) -> Separable {
    Separable {
        dim,
        value: |x| Some(0.5 * STIFFNESS * x * x),
        slope: |x| STIFFNESS * x,
        curvature: |_| STIFFNESS,
    }
}

/// Stiffness of [`springs`].
pub(crate) const STIFFNESS: f64 = 9.0;

/// Asserts that two tensors agree entry by entry within `tolerance`.
///
/// # Panics
///
/// Panics with both tensors if any pair of entries is further apart or NaN.
#[track_caller]
pub(crate) fn assert_tensor_close(actual: &Mat3<f64>, expected: &Mat3<f64>, tolerance: f64) {
    let close = actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .all(|(left, right)| (left - right).abs() <= tolerance);

    assert!(
        close,
        "{actual:?} differs from {expected:?} by more than {tolerance}"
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

    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "entry {index}: {left} differs from {right} by more than {tolerance}"
        );
    }
}

/// Returns the rotation by `angle` radians about `axis` (Rodrigues' formula).
pub(crate) fn rotation(axis: [f64; 3], angle: f64) -> Mat3<f64> {
    let length = axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let generator = tensor::skew(&axis.map(|component| component / length));
    let squared = tensor::mul(&generator, &generator);
    let partial = tensor::add_scaled(&tensor::identity(), angle.sin(), &generator);

    tensor::add_scaled(&partial, 1.0 - angle.cos(), &squared)
}

/// A tetrahedral mesh of the box `[0, length] x [0, 1] x [0, 1]` with `n` unit cubes along
/// the first axis, six positively oriented tetrahedra per cube.
pub(crate) fn bar(n: usize) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let id = |corner: [usize; 3]| u32::try_from(corner[0] * 4 + corner[1] * 2 + corner[2]).unwrap();
    let nodes = (0..(n + 1) * 4)
        .map(|k| [k / 4, k / 2 % 2, k % 2].map(|index| f64::from(u32::try_from(index).unwrap())))
        .collect();
    let orders = [
        ([0, 1, 2], true),
        ([1, 2, 0], true),
        ([2, 0, 1], true),
        ([0, 2, 1], false),
        ([1, 0, 2], false),
        ([2, 1, 0], false),
    ];
    let mut cells = Vec::new();

    for cube in 0..n {
        for (order, even) in orders {
            let mut corner = [cube, 0, 0];
            let mut cell = [id(corner); 4];

            for (slot, axis) in order.into_iter().enumerate() {
                corner[axis] += 1;
                cell[slot + 1] = id(corner);
            }

            if !even {
                cell.swap(2, 3);
            }

            cells.push(cell);
        }
    }

    (nodes, cells)
}

/// Flattens node positions into a degree-of-freedom vector.
pub(crate) fn flatten(nodes: &[[f64; 3]]) -> Vec<f64> {
    nodes.iter().flatten().copied().collect()
}

/// Returns a reproducible number in `[-1, 1]` for an integer seed.
pub(crate) fn noise(seed: usize) -> f64 {
    let angle = 12.9898 * f64::from(u32::try_from(seed + 1).unwrap());

    (angle * angle).sin()
}
