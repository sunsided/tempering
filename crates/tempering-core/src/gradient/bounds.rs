//! Box constraints `lower <= x <= upper` on the unknowns of a minimization.

use crate::gradient::error::ensure_len;
use crate::gradient::{Error, Float};

/// Lower and upper bounds on every unknown, borrowed from the caller.
///
/// Infinite bounds are allowed and mean "unbounded on that side". A bound equal on both
/// sides fixes the unknown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds<'a, F> {
    /// The lowest admissible value of each unknown. Never above the matching upper bound.
    lower: &'a [F],
    /// The highest admissible value of each unknown.
    upper: &'a [F],
}

impl<'a, F: Float> Bounds<'a, F> {
    /// Combines a lower and an upper bound per unknown.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the slices differ in length and
    /// [`Error::InvalidBounds`] if a bound is NaN or a lower bound is above its upper bound.
    pub fn new(lower: &'a [F], upper: &'a [F]) -> Result<Self, Error> {
        ensure_len(lower.len(), upper.len())?;

        let ordered = lower.iter().zip(upper).all(|(low, high)| low <= high);

        if !ordered {
            return Err(Error::InvalidBounds);
        }

        Ok(Self { lower, upper })
    }

    /// Number of unknowns the bounds are for.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.lower.len()
    }

    /// Returns `true` if the bounds are for no unknown at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }

    /// The lower bounds.
    #[must_use]
    pub const fn lower(&self) -> &'a [F] {
        self.lower
    }

    /// The upper bounds.
    #[must_use]
    pub const fn upper(&self) -> &'a [F] {
        self.upper
    }

    /// Clamps `value` into the admissible interval of unknown `index`.
    pub(crate) fn clamp(&self, index: usize, value: F) -> F {
        value.max(self.lower[index]).min(self.upper[index])
    }

    /// Moves every entry of `x` into its interval.
    pub(crate) fn project(&self, x: &mut [F]) {
        for (index, entry) in x.iter_mut().enumerate() {
            *entry = self.clamp(index, *entry);
        }
    }

    /// Returns `true` if unknown `index` sits on a bound that its gradient pushes against,
    /// so that a descent step cannot move it.
    pub(crate) fn is_blocking(&self, index: usize, value: F, gradient: F) -> bool {
        (value <= self.lower[index] && gradient > F::ZERO)
            || (value >= self.upper[index] && gradient < F::ZERO)
    }
}

/// Returns the largest entry magnitude of the projected gradient
/// `clamp(x - g) - x`, or of `g` itself without bounds.
///
/// It vanishes exactly at the stationary points of the bounded problem, which makes it the
/// convergence measure of [`Lbfgs`](crate::gradient::Lbfgs).
pub(crate) fn projected_gradient_norm<F: Float>(
    bounds: Option<&Bounds<'_, F>>,
    x: &[F],
    gradient: &[F],
) -> F {
    let Some(bounds) = bounds else {
        return crate::gradient::vector::max_abs(gradient);
    };

    x.iter()
        .zip(gradient)
        .enumerate()
        .fold(F::ZERO, |largest, (index, (&value, &slope))| {
            let projected = bounds.clamp(index, value - slope) - value;

            largest.max(projected.abs())
        })
}

#[cfg(test)]
mod tests {
    use super::{Bounds, projected_gradient_norm};
    use crate::gradient::Error;

    /// Crossed or NaN bounds are rejected, infinite ones accepted.
    #[test]
    fn validation() {
        assert_eq!(Bounds::new(&[1.0], &[0.0]), Err(Error::InvalidBounds));
        assert_eq!(Bounds::new(&[f64::NAN], &[0.0]), Err(Error::InvalidBounds));
        assert!(matches!(
            Bounds::new(&[0.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(Bounds::new(&[f64::NEG_INFINITY], &[f64::INFINITY]).is_ok());
    }

    /// Projection clamps each entry into its own interval.
    #[test]
    fn projection() {
        let bounds = Bounds::new(&[0.0, -1.0], &[1.0, 1.0]).unwrap();
        let mut x = [2.0, -3.0];

        bounds.project(&mut x);

        assert_eq!(x, [1.0, -1.0]);
        assert_eq!(bounds.len(), 2);
        assert!(!bounds.is_empty());
    }

    /// A gradient pushing into an active bound does not count toward the norm.
    #[test]
    fn projected_norm_ignores_blocked_entries() {
        let bounds = Bounds::new(&[0.0, 0.0], &[1.0, 1.0]).unwrap();
        let x = [0.0, 0.5];
        let gradient = [5.0, 0.25];

        assert_eq!(projected_gradient_norm(Some(&bounds), &x, &gradient), 0.25);
        assert_eq!(projected_gradient_norm(None, &x, &gradient), 5.0);
        assert!(bounds.is_blocking(0, 0.0, 5.0));
        assert!(!bounds.is_blocking(1, 0.5, 0.25));
    }
}
