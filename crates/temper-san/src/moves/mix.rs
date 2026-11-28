//! A fixed-weight mixture of generators.

use crate::{Error, Proposal, TemperatureOf, TransactionalProblem};
use rand_core::Rng;

use crate::moves::index::below;

/// Picks one of several generators by fixed integer weights, then lets it propose.
///
/// `G` is a tuple of two to six generators that all propose moves of the same problem.
/// A mixture of symmetric kernels with fixed weights is symmetric, so the result can be
/// wrapped in [`Symmetric`](crate::Symmetric) like its parts.
///
/// Draws one word for the choice, plus what the chosen generator draws.
///
/// ```
/// use temper_san::moves::{Mix, Relocations, Reversals, Swaps};
///
/// // 2-opt four times as often as each of the other two.
/// let mix = Mix::new((Reversals, Swaps, Relocations), [4, 1, 1])?;
/// assert_eq!(mix.weights(), &[4, 1, 1]);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mix<G, const N: usize> {
    /// The generators.
    generators: G,
    /// Weight of each generator. Their sum is positive and fits a `u64`.
    weights: [u32; N],
}

impl<G, const N: usize> Mix<G, N> {
    /// Creates the mixture.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if every weight is zero.
    pub fn new(generators: G, weights: [u32; N]) -> Result<Self, Error> {
        if weights.iter().all(|&weight| weight == 0) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            generators,
            weights,
        })
    }

    /// Returns the weights.
    #[must_use]
    pub const fn weights(&self) -> &[u32; N] {
        &self.weights
    }

    /// Returns the generators.
    #[must_use]
    pub const fn generators(&self) -> &G {
        &self.generators
    }

    /// Returns the generators mutably, for example to adapt a step size.
    pub const fn generators_mut(&mut self) -> &mut G {
        &mut self.generators
    }

    /// Draws the index of a generator with probability proportional to its weight.
    fn choose<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let total: u64 = self.weights.iter().copied().map(u64::from).sum();
        let total = usize::try_from(total).unwrap_or(usize::MAX);
        let mut ticket = below(rng, total) as u64;

        for (index, &weight) in self.weights.iter().enumerate() {
            if ticket < u64::from(weight) {
                return index;
            }

            ticket -= u64::from(weight);
        }

        N - 1
    }
}

/// Implements [`Proposal`] for a mixture of a tuple of generators.
macro_rules! impl_mix {
    ($len:literal; $($generator:ident $index:tt),+) => {
        impl<P, $($generator),+> Proposal<P> for Mix<($($generator,)+), $len>
        where
            P: TransactionalProblem + ?Sized,
            $($generator: Proposal<P>,)+
        {
            fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
                match self.choose(rng) {
                    $($index => self.generators.$index.propose(problem, rng),)+
                    _ => unreachable!("the choice is below the number of generators"),
                }
            }

            fn propose_at<R: Rng + ?Sized>(
                &mut self,
                problem: &P,
                temperature: TemperatureOf<P>,
                rng: &mut R,
            ) -> P::Move {
                match self.choose(rng) {
                    $($index => self.generators.$index.propose_at(problem, temperature, rng),)+
                    _ => unreachable!("the choice is below the number of generators"),
                }
            }
        }
    };
}

impl_mix!(2; A 0, B 1);
impl_mix!(3; A 0, B 1, C 2);
impl_mix!(4; A 0, B 1, C 2, D 3);
impl_mix!(5; A 0, B 1, C 2, D 3, E 4);
impl_mix!(6; A 0, B 1, C 2, D 3, E 4, F 5);
