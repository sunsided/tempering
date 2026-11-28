//! The town as an optimization problem for simulated annealing.
//!
//! Annealing does not search over actions. It searches over the order in which the packages
//! are delivered; [`Town::plan_for_order`] turns an order into a plan by riding shortest
//! paths. The energy is the plan's number of rides, and a move swaps two packages in the
//! order. Swapping changes at most four legs of the route, so a move is evaluated in
//! constant time ([`ReversibleProblem::evaluate`]) instead of by re-pricing the whole route.

use rand_core::Rng;
use tempering::rng::Xoshiro256PlusPlus;
use tempering::{Annealer, Evaluation, Geometric, Proposal, ReversibleProblem, Symmetric};
use tempering_core::Budget;

use crate::town::{Place, Town};

/// A delivery order and the town it is for.
#[derive(Debug, Clone)]
pub struct Route<'a> {
    /// The town.
    town: &'a Town,
    /// Package indices in delivery order. A permutation.
    order: Vec<usize>,
}

/// Swaps the packages at two positions of the order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    /// The first position. Below the second.
    first: usize,
    /// The second position.
    second: usize,
}

impl Swap {
    /// Creates the swap of positions `a` and `b`, in either order.
    ///
    /// # Panics
    ///
    /// Panics if `a` equals `b`.
    #[must_use]
    pub fn new(a: usize, b: usize) -> Self {
        assert_ne!(a, b, "a swap exchanges two different positions");

        Self {
            first: a.min(b),
            second: a.max(b),
        }
    }
}

impl<'a> Route<'a> {
    /// Creates a route that delivers the packages in `order`.
    ///
    /// # Panics
    ///
    /// Panics if `order` is not a permutation of the town's packages.
    #[must_use]
    pub fn new(town: &'a Town, order: Vec<usize>) -> Self {
        let mut sorted = order.clone();
        sorted.sort_unstable();

        assert!(
            sorted.iter().copied().eq(0..town.packages().len()),
            "an order names every package once"
        );

        Self { town, order }
    }

    /// Returns the delivery order.
    #[must_use]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Returns the number of rides of the whole route.
    #[must_use]
    pub fn rides(&self) -> u32 {
        (0..self.order.len())
            .map(|position| self.leg(&self.order, position))
            .sum()
    }

    /// Returns the rides of the leg that delivers the package at `position` of `order`: from
    /// where the courier is to the pick-up, then to the address.
    fn leg(&self, order: &[usize], position: usize) -> u32 {
        let start: Place = position
            .checked_sub(1)
            .map_or(0, |previous| self.town.packages()[order[previous]].to);
        let package = self.town.packages()[order[position]];

        self.town.distance(start, package.from) + self.town.distance(package.from, package.to)
    }

    /// Returns the rides of the legs a swap can change: those of both positions and of the
    /// positions right after them, each counted once.
    fn affected(&self, order: &[usize], swap: Swap) -> u32 {
        let mut positions = [swap.first, swap.first + 1, swap.second, swap.second + 1];
        positions.sort_unstable();

        let mut total = 0;
        let mut last = None;

        for position in positions {
            if position < order.len() && last != Some(position) {
                total += self.leg(order, position);
                last = Some(position);
            }
        }

        total
    }
}

impl ReversibleProblem for Route<'_> {
    type Move = Swap;
    type Undo = Swap;
    type Energy = f64;

    fn energy(&self) -> f64 {
        f64::from(self.rides())
    }

    fn evaluate(&self, swap: &Swap) -> Evaluation<f64> {
        let before = self.affected(&self.order, *swap);
        let mut swapped = self.order.clone();
        swapped.swap(swap.first, swap.second);
        let after = self.affected(&swapped, *swap);

        Evaluation::new(f64::from(after) - f64::from(before))
    }

    fn apply(&mut self, swap: &Swap, _delta: f64) -> Swap {
        self.order.swap(swap.first, swap.second);

        *swap
    }

    fn undo(&mut self, swap: Swap) {
        self.order.swap(swap.first, swap.second);
    }
}

/// Proposes a swap of two distinct positions, uniformly. Symmetric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformSwap;

impl Proposal<Route<'_>> for UniformSwap {
    fn propose<R: Rng + ?Sized>(&mut self, route: &Route<'_>, rng: &mut R) -> Swap {
        let length = u64::try_from(route.order.len()).expect("few packages");
        let first = rng.next_u64() % length;
        let offset = 1 + rng.next_u64() % (length - 1);
        let second = (first + offset) % length;
        let index = |value: u64| usize::try_from(value).expect("below the order length");

        Swap::new(index(first), index(second))
    }
}

/// The outcome of an annealing run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// The best delivery order found.
    pub order: Vec<usize>,
    /// Its number of rides.
    pub rides: u32,
    /// Proposals evaluated.
    pub evaluations: u64,
}

/// Anneals the delivery order from `start` for `steps` proposals.
///
/// The schedule cools geometrically from a temperature of 8 rides to 0.05 over the run.
///
/// # Panics
///
/// Panics if the town has fewer than two packages or `steps` is zero.
#[must_use]
pub fn solve(town: &Town, start: Vec<usize>, steps: u32, seed: u64) -> Outcome {
    let mut route = Route::new(town, start);
    let mut best = route.clone();
    let schedule = Geometric::between(8.0, 0.05, u64::from(steps)).expect("valid schedule");
    let mut annealer = Annealer::new(schedule, &route).expect("finite energy");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut best_rides = route.rides();

    for _ in 0..steps {
        annealer
            .advance(
                &mut route,
                &mut Symmetric(UniformSwap),
                &mut rng,
                &mut Budget::Steps(1),
            )
            .expect("swaps of a permutation are always valid");

        if route.rides() < best_rides {
            best_rides = route.rides();
            best = route.clone();
        }
    }

    Outcome {
        order: best.order,
        rides: best_rides,
        evaluations: annealer.state().stats.proposals(),
    }
}
