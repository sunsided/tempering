//! The curvature pairs of L-BFGS and the two-loop recursion over them.

use crate::gradient::Float;
use crate::gradient::vector::{add_scaled, dot};

/// Where the newest of the stored curvature pairs sits in the ring buffers of the
/// workspace, and how many are stored.
///
/// The pairs themselves (`s = x_new - x_old`, `y = g_new - g_old`, and `rho = 1 / s.y`)
/// live in the caller's workspace; this is the bookkeeping that survives between calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Memory {
    /// Capacity in pairs. At least one.
    capacity: usize,
    /// Number of stored pairs, at most `capacity`.
    len: usize,
    /// Slot the next pair is written to.
    next: usize,
}

/// The ring buffers of the pairs, borrowed from the workspace.
pub(super) struct Pairs<'w, F> {
    /// `capacity` position differences of `dim` entries each, slot after slot.
    pub(super) s: &'w mut [F],
    /// `capacity` gradient differences, laid out like `s`.
    pub(super) y: &'w mut [F],
    /// `1 / (s . y)` per slot.
    pub(super) rho: &'w mut [F],
    /// The coefficients of the first loop, per slot.
    pub(super) alpha: &'w mut [F],
}

impl Memory {
    /// Empty memory for `capacity` pairs.
    pub(super) const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            len: 0,
            next: 0,
        }
    }

    /// Number of stored pairs.
    pub(super) const fn len(&self) -> usize {
        self.len
    }

    /// Forgets every pair, which turns the next direction into steepest descent.
    pub(super) const fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    /// Slot of the `age`-th newest pair, zero being the newest.
    const fn slot(&self, age: usize) -> usize {
        (self.next + self.capacity - 1 - age) % self.capacity
    }

    /// Stores the pair `(step, change)` if its curvature `step . change` is safely positive,
    /// overwriting the oldest pair when full.
    ///
    /// A pair with non-positive curvature, which a backtracking search without a curvature
    /// condition can produce, would make the inverse Hessian estimate indefinite; it is
    /// skipped. Returns `true` if the pair was stored.
    pub(super) fn push<F: Float>(
        &mut self,
        pairs: &mut Pairs<'_, F>,
        step: &[F],
        change: &[F],
    ) -> bool {
        let curvature = dot(step, change);
        let threshold = F::EPSILON * dot(change, change);

        if !(curvature.is_finite() && curvature > threshold && curvature > F::ZERO) {
            return false;
        }

        let dim = step.len();
        let slot = self.next;

        pairs.s[slot * dim..(slot + 1) * dim].copy_from_slice(step);
        pairs.y[slot * dim..(slot + 1) * dim].copy_from_slice(change);
        pairs.rho[slot] = F::ONE / curvature;

        self.next = (self.next + 1) % self.capacity;
        self.len = (self.len + 1).min(self.capacity);

        true
    }

    /// Replaces `q`, a gradient on entry, with the L-BFGS estimate of the inverse Hessian
    /// applied to it.
    ///
    /// The initial matrix is `gamma I` with `gamma = s.y / y.y` of the newest pair, the
    /// usual scaling that makes the first trial step of every iteration well sized. Must
    /// not be called with no pairs stored.
    pub(super) fn apply_inverse<F: Float>(&self, pairs: &mut Pairs<'_, F>, q: &mut [F]) {
        let dim = q.len();

        for age in 0..self.len {
            let slot = self.slot(age);
            let s = &pairs.s[slot * dim..(slot + 1) * dim];
            let y = &pairs.y[slot * dim..(slot + 1) * dim];
            let alpha = pairs.rho[slot] * dot(s, q);

            pairs.alpha[slot] = alpha;
            add_scaled(q, -alpha, y);
        }

        let newest = self.slot(0);
        let y = &pairs.y[newest * dim..(newest + 1) * dim];
        let gamma = F::ONE / (pairs.rho[newest] * dot(y, y));

        crate::gradient::vector::scale(q, gamma);

        for age in (0..self.len).rev() {
            let slot = self.slot(age);
            let s = &pairs.s[slot * dim..(slot + 1) * dim];
            let y = &pairs.y[slot * dim..(slot + 1) * dim];
            let beta = pairs.rho[slot] * dot(y, q);

            add_scaled(q, pairs.alpha[slot] - beta, s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Memory, Pairs};

    /// With pairs from a quadratic `diag(1, 4)`, the estimate reproduces its inverse on
    /// both axes.
    #[test]
    fn two_pairs_recover_a_diagonal_inverse() {
        let mut s = [0.0; 4];
        let mut y = [0.0; 4];
        let mut rho = [0.0; 2];
        let mut alpha = [0.0; 2];
        let mut pairs = Pairs {
            s: &mut s,
            y: &mut y,
            rho: &mut rho,
            alpha: &mut alpha,
        };
        let mut memory = Memory::new(2);

        assert!(memory.push(&mut pairs, &[1.0, 0.0], &[1.0, 0.0]));
        assert!(memory.push(&mut pairs, &[0.0, 1.0], &[0.0, 4.0]));

        let mut q = [2.0_f64, 8.0];
        memory.apply_inverse(&mut pairs, &mut q);

        assert!(
            (q[0] - 2.0).abs() < 1e-12 && (q[1] - 2.0).abs() < 1e-12,
            "{q:?}"
        );
    }

    /// A pair of negative curvature is skipped; a full ring overwrites the oldest pair.
    #[test]
    fn push_skips_bad_pairs_and_wraps() {
        let mut s = [0.0; 2];
        let mut y = [0.0; 2];
        let mut rho = [0.0; 1];
        let mut alpha = [0.0; 1];
        let mut pairs = Pairs {
            s: &mut s,
            y: &mut y,
            rho: &mut rho,
            alpha: &mut alpha,
        };
        let mut memory = Memory::new(1);

        assert!(!memory.push(&mut pairs, &[1.0, 0.0], &[-1.0, 0.0]));
        assert_eq!(memory.len(), 0);

        assert!(memory.push(&mut pairs, &[1.0, 0.0], &[2.0, 0.0]));
        assert!(memory.push(&mut pairs, &[0.0, 1.0], &[0.0, 3.0]));
        assert_eq!(memory.len(), 1);
        assert_eq!(pairs.s, &[0.0, 1.0]);

        memory.clear();
        assert_eq!(memory.len(), 0);
    }
}
