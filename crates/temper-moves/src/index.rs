//! Uniform integer draws shared by the generators, with a fixed consumption of random words.
//!
//! Every function here draws a fixed number of 64-bit words, whatever the bound, so that
//! the random-number stream of a run does not depend on the size of the problem in ways a
//! reader would not expect.

use rand_core::Rng;

/// Draws an index below `bound` from one 64-bit word; zero if `bound` is zero.
///
/// Maps the word to the range by multiplication instead of by remainder: no division, and
/// the same result on every target. The bias towards some indices is below `bound / 2^64`.
///
/// # Panics
///
/// Never: the scaled word is below `bound` and therefore fits a `usize`.
pub fn below<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> usize {
    let scaled = (u128::from(rng.next_u64()) * bound as u128) >> 64;

    usize::try_from(scaled).expect("the product of a word and a bound, shifted, is below the bound")
}

/// Draws a uniformly random unordered pair of distinct indices below `bound`, smaller first.
///
/// Draws two words. For a bound below two there is no such pair, and `(0, 0)` is returned.
pub fn distinct_pair<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> (usize, usize) {
    let first = below(rng, bound);

    // An offset of 1..bound from `first`, wrapped around, is any other index.
    let offset = 1 + below(rng, bound.saturating_sub(1));
    let second = (first + offset) % bound.max(1);

    if bound < 2 {
        return (0, 0);
    }

    (first.min(second), first.max(second))
}

/// Draws one fair bit from one 64-bit word, from its highest bit.
pub fn coin<R: Rng + ?Sized>(rng: &mut R) -> bool {
    rng.next_u64() >> 63 == 1
}

#[cfg(test)]
mod tests {
    use temper_san::rng::SplitMix64;

    use super::{below, coin, distinct_pair};

    /// Indices stay below the bound and reach both ends of the range.
    #[test]
    fn below_covers_the_range() {
        let mut rng = SplitMix64::new(1);
        let mut seen = [false; 7];

        for _ in 0..500 {
            seen[below(&mut rng, 7)] = true;
        }

        assert_eq!(seen, [true; 7]);
    }

    /// Pairs are distinct and ordered, and every pair of a small range turns up.
    #[test]
    fn pairs_are_distinct_ordered_and_complete() {
        let mut rng = SplitMix64::new(2);
        let mut seen = [[false; 4]; 4];

        for _ in 0..1_000 {
            let (a, b) = distinct_pair(&mut rng, 4);
            assert!(a < b);
            seen[a][b] = true;
        }

        let found = (0..4).flat_map(|a| (a + 1..4).map(move |b| (a, b)));
        assert!(found.clone().all(|(a, b)| seen[a][b]));
    }

    /// A bound below two yields the no-op pair and still draws two words.
    #[test]
    fn degenerate_pair_bounds_consume_two_words() {
        let mut rng = SplitMix64::new(3);
        let mut reference = rng.clone();

        assert_eq!(distinct_pair(&mut rng, 1), (0, 0));
        below(&mut reference, 1);
        below(&mut reference, 1);
        assert_eq!(coin(&mut rng), coin(&mut reference));
    }
}
