//! The single-bit flip proposal.

use core::borrow::Borrow;

use planning_qubo::Coefficient;
use rand_core::Rng;
use temper_san::{Energy, Proposal};

use crate::{Model, Move, QuboState};

/// The order in which [`Flips`] visits the variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Order {
    /// One variable after the other in index order, starting over after the last. A pass
    /// over all variables is a *sweep*. Draws no random numbers.
    #[default]
    InOrder,
    /// A variable picked uniformly at random for every proposal. One 32-bit draw each.
    Uniform,
}

/// Proposes to flip one variable.
///
/// Either order leaves the Boltzmann distribution invariant under the Metropolis rule:
/// a uniform pick is a symmetric kernel, and a fixed sweep is a composition of single-site
/// updates that each preserve it. Wrap the proposal in
/// [`Symmetric`](temper_san::Symmetric) to hand it to the annealer.
///
/// [`Moves`](crate::Moves) adds moves inside and between exactly-one groups to the flips.
///
/// The proposal keeps the position of an in-order sweep, so a run that is stopped and
/// resumed continues at the same variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Flips {
    /// How the next variable is chosen.
    order: Order,
    /// The next variable of an in-order sweep. Below the variable count when used.
    next: usize,
}

impl Flips {
    /// Creates a proposal that visits the variables in `order`.
    #[must_use]
    pub const fn new(order: Order) -> Self {
        Self { order, next: 0 }
    }

    /// Creates a proposal that sweeps the variables in index order.
    #[must_use]
    pub const fn in_order() -> Self {
        Self::new(Order::InOrder)
    }

    /// Creates a proposal that picks a variable uniformly at random.
    #[must_use]
    pub const fn uniform() -> Self {
        Self::new(Order::Uniform)
    }

    /// Starts the next in-order sweep at variable zero again.
    pub const fn restart(&mut self) {
        self.next = 0;
    }

    /// Returns the variable to flip among `variables` variables.
    ///
    /// # Panics
    ///
    /// Panics if `variables` is zero: there is nothing to flip.
    pub fn pick<R: Rng + ?Sized>(&mut self, variables: usize, rng: &mut R) -> usize {
        assert!(variables > 0, "a model without variables has no flips");

        match self.order {
            Order::InOrder => self.advance(variables),
            Order::Uniform => uniform_below(variables, rng),
        }
    }

    /// Returns the next variable of the sweep and moves on.
    const fn advance(&mut self, variables: usize) -> usize {
        let variable = self.next % variables;
        self.next = (variable + 1) % variables;

        variable
    }
}

/// Returns an index below `bound` from one 32-bit draw, by multiply and shift.
///
/// The bias is below `bound / 2³²`; models with more than 2³² variables are out of reach
/// of a single draw and of this sampler.
pub(crate) fn uniform_below<R: Rng + ?Sized>(bound: usize, rng: &mut R) -> usize {
    let bound = u64::try_from(bound).unwrap_or(u64::MAX);
    let scaled = (u64::from(rng.next_u32()) * bound.min(1 << 32)) >> 32;

    usize::try_from(scaled).unwrap_or(0)
}

impl<T, M> Proposal<QuboState<T, M>> for Flips
where
    T: Coefficient + Energy,
    M: Borrow<Model<T>>,
{
    /// Returns the flip of the next variable.
    ///
    /// # Panics
    ///
    /// Panics if the model has no variables.
    fn propose<R: Rng + ?Sized>(&mut self, state: &QuboState<T, M>, rng: &mut R) -> Move {
        Move::flip(self.pick(state.bits().len(), rng))
    }
}

#[cfg(test)]
mod tests {
    use temper_san::rng::Xoshiro256PlusPlus;

    use super::Flips;

    /// An in-order proposal walks the variables round and round, and can be restarted.
    #[test]
    fn in_order_sweeps_wrap_around() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut flips = Flips::in_order();
        let picks: [usize; 7] = core::array::from_fn(|_| flips.pick(3, &mut rng));

        assert_eq!(picks, [0, 1, 2, 0, 1, 2, 0]);

        flips.restart();
        assert_eq!(flips.pick(3, &mut rng), 0);
    }

    /// Uniform picks stay in range and reach every variable.
    #[test]
    fn uniform_picks_cover_the_range() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let mut flips = Flips::uniform();
        let mut seen = [false; 5];

        for _ in 0..200 {
            seen[flips.pick(5, &mut rng)] = true;
        }

        assert_eq!(seen, [true; 5]);
    }
}
