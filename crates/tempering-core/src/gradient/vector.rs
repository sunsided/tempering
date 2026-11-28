//! Dense vector kernels on slices, shared by the checks and the minimizer.

use crate::gradient::Float;

/// Returns the dot product of two slices of equal length.
pub(crate) fn dot<F: Float>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::ZERO, |sum, (&x, &y)| sum + x * y)
}

/// Returns the Euclidean norm.
pub(crate) fn norm<F: Float>(a: &[F]) -> F {
    dot(a, a).sqrt()
}

/// Returns the largest magnitude of an entry, zero for an empty slice.
pub(crate) fn max_abs<F: Float>(a: &[F]) -> F {
    a.iter().fold(F::ZERO, |largest, &x| largest.max(x.abs()))
}

/// Computes `y += factor * x`.
pub(crate) fn add_scaled<F: Float>(y: &mut [F], factor: F, x: &[F]) {
    for (target, &source) in y.iter_mut().zip(x) {
        *target += factor * source;
    }
}

/// Writes `base + factor * direction` into `out`.
pub(crate) fn copy_shifted<F: Float>(out: &mut [F], base: &[F], factor: F, direction: &[F]) {
    for ((target, &start), &step) in out.iter_mut().zip(base).zip(direction) {
        *target = start + factor * step;
    }
}

/// Multiplies every entry by `factor`.
pub(crate) fn scale<F: Float>(a: &mut [F], factor: F) {
    for entry in a {
        *entry *= factor;
    }
}

#[cfg(test)]
mod tests {
    use super::{add_scaled, copy_shifted, dot, max_abs, norm, scale};

    /// The kernels compute what their names say on a small example.
    #[test]
    fn kernels() {
        let a = [3.0, -4.0];
        let mut y = [1.0, 1.0];
        let mut out = [0.0; 2];

        assert_eq!(dot(&a, &a), 25.0);
        assert_eq!(norm(&a), 5.0);
        assert_eq!(max_abs(&a), 4.0);

        add_scaled(&mut y, 2.0, &a);
        assert_eq!(y, [7.0, -7.0]);

        copy_shifted(&mut out, &y, -1.0, &a);
        assert_eq!(out, [4.0, -3.0]);

        scale(&mut out, 0.5);
        assert_eq!(out, [2.0, -1.5]);
    }
}
