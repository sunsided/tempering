//! Ready-made symmetric move generators for factor graphs.

use rand_core::Rng;
use temper_san::{Error, Proposal};

use crate::{Change, Factor, FactorGraph};

/// Proposes to set a uniformly chosen variable to a uniformly chosen value of a domain.
///
/// The domain is the same for all variables. The current value may be drawn again, which
/// makes the move a no-op; that keeps the kernel symmetric without a rejection loop. Wrap
/// it in [`Symmetric`](temper_san::Symmetric) to hand it to an annealer.
///
/// Draws two words from the generator per proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssignFrom<'d, V> {
    /// The values a variable can take. Never empty.
    domain: &'d [V],
}

impl<'d, V> AssignFrom<'d, V> {
    /// Creates the proposal for a domain of values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `domain` is empty.
    pub const fn new(domain: &'d [V]) -> Result<Self, Error> {
        if domain.is_empty() {
            return Err(Error::InvalidParameter);
        }

        Ok(Self { domain })
    }

    /// Returns the values a variable can take.
    #[must_use]
    pub const fn domain(&self) -> &'d [V] {
        self.domain
    }
}

impl<V: Copy, F: Factor<V>> Proposal<FactorGraph<'_, V, F>> for AssignFrom<'_, V> {
    fn propose<R: Rng + ?Sized>(
        &mut self,
        graph: &FactorGraph<'_, V, F>,
        rng: &mut R,
    ) -> Change<V> {
        let variable = pick(rng, graph.values().len());
        let value = self.domain[pick(rng, self.domain.len())];

        Change::Assign { variable, value }
    }
}

/// Proposes to exchange the values of two distinct, uniformly chosen variables.
///
/// The move for permutation problems: it never changes which values are in use, only where
/// they are. On a graph with a single variable it proposes the no-op swap of that variable
/// with itself. Wrap it in [`Symmetric`](temper_san::Symmetric) to hand it to an annealer.
///
/// Draws two words from the generator per proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SwapTwo;

impl<V: Copy, F: Factor<V>> Proposal<FactorGraph<'_, V, F>> for SwapTwo {
    fn propose<R: Rng + ?Sized>(
        &mut self,
        graph: &FactorGraph<'_, V, F>,
        rng: &mut R,
    ) -> Change<V> {
        let variables = graph.values().len();
        let first = pick(rng, variables);

        // An offset of 1..variables from `first`, wrapped around, is any other variable.
        let offset = 1 + pick(rng, variables.saturating_sub(1));
        let second = (first + offset) % variables.max(1);

        Change::Swap { first, second }
    }
}

/// Draws an index below `bound` from one 64-bit word; zero if `bound` is zero.
///
/// Maps the word to the range by multiplication instead of by remainder: no division, and
/// the same result on every target. The bias towards some indices is below `bound / 2^64`.
fn pick<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> usize {
    let scaled = (u128::from(rng.next_u64()) * bound as u128) >> 64;

    usize::try_from(scaled).expect("the product of a word and a bound, shifted, is below the bound")
}

#[cfg(test)]
mod tests {
    use rand_core::Rng;
    use temper_san::rng::SplitMix64;

    use super::pick;

    /// Indices stay below the bound and reach both ends of the range.
    #[test]
    fn picks_cover_the_range() {
        let mut rng = SplitMix64::new(1);
        let mut seen = [false; 7];

        for _ in 0..500 {
            seen[pick(&mut rng, 7)] = true;
        }

        assert_eq!(seen, [true; 7]);
    }

    /// A bound of zero or one always yields index zero and still consumes one word.
    #[test]
    fn degenerate_bounds_yield_zero() {
        let mut rng = SplitMix64::new(2);
        let mut reference = rng.clone();

        assert_eq!(pick(&mut rng, 0), 0);
        assert_eq!(pick(&mut rng, 1), 0);

        reference.next_u64();
        reference.next_u64();
        assert_eq!(rng.next_u64(), reference.next_u64());
    }
}
