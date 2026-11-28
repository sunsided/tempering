//! Constitutive laws, independent of elements and quadrature.
//!
//! A material maps a strain to a stress and an energy density at one point. It knows nothing
//! about shape functions; the [`kernel`](crate::kernel) module combines the two.

mod linear;

pub use linear::LinearIsotropic;

use crate::Scalar;

/// Returns the small-strain tensor: the symmetric part of a displacement gradient.
///
/// The antisymmetric part, an infinitesimal rotation, is discarded. That makes the measure
/// blind to small rigid rotations and wrong for large ones.
#[must_use]
pub fn small_strain<S: Scalar, const D: usize>(gradient: &[[S; D]; D]) -> [[S; D]; D] {
    let half = S::from_f64(0.5);

    core::array::from_fn(|i| core::array::from_fn(|j| half * (gradient[i][j] + gradient[j][i])))
}

/// Returns the trace of a square tensor.
#[must_use]
pub fn trace<S: Scalar, const D: usize>(tensor: &[[S; D]; D]) -> S {
    tensor
        .iter()
        .enumerate()
        .fold(S::ZERO, |sum, (axis, row)| sum + row[axis])
}

/// Returns the full contraction `a : b`, the sum of the products of matching entries.
#[must_use]
pub fn double_dot<S: Scalar, const D: usize>(a: &[[S; D]; D], b: &[[S; D]; D]) -> S {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(S::ZERO, |sum, (&left, &right)| sum + left * right)
}

#[cfg(test)]
mod tests {
    use super::{double_dot, small_strain, trace};
    use crate::testing::assert_close;

    /// A pure infinitesimal rotation has no strain.
    #[test]
    fn rotation_has_no_small_strain() {
        let rotation = [[0.0, -0.3], [0.3, 0.0]];

        assert_eq!(small_strain(&rotation), [[0.0, 0.0], [0.0, 0.0]]);
    }

    /// The strain of a general gradient is its symmetric part.
    #[test]
    fn strain_is_the_symmetric_part() {
        let strain = small_strain(&[[1.0, 2.0], [4.0, 3.0]]);

        assert_eq!(strain, [[1.0, 3.0], [3.0, 3.0]]);
        assert_close(trace(&strain), 4.0, 0.0);
        assert_close(double_dot(&strain, &strain), 28.0, 0.0);
    }
}
