//! The proposal: reassign a customer, or shift a depot by a temperature-sized step.

use rand_core::Rng;
use temper_san::Proposal;

use crate::{CUSTOMERS, DEPOTS, MAP, Move, Placement};

/// Proposes [`Move::Reassign`] and [`Move::Shift`] with equal probability.
///
/// Shifts are uniform in a square whose half-width is half the temperature, between
/// [`MIN_STEP`] and [`MAX_STEP`] kilometres, clipped so the depot stays on the map. The
/// kernel is symmetric at any one temperature except at the edge of the map, where the
/// clipping biases it slightly inward; that does not matter for an optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Moves;

/// Smallest half-width of a depot shift, in kilometres.
pub const MIN_STEP: f64 = 0.05;

/// Largest half-width of a depot shift, in kilometres.
pub const MAX_STEP: f64 = 10.0;

/// Returns a uniform index below `bound`.
fn index<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> usize {
    let bound = u64::try_from(bound).expect("the example's counts fit into 64 bits");

    usize::try_from(rng.next_u64() % bound).expect("an index below a usize bound fits")
}

/// Returns a uniform number in `[-1, 1)`.
fn symmetric<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    f64::from(rng.next_u32()) / 2_147_483_648.0 - 1.0
}

impl Moves {
    /// A depot shift of half-width `step`, clipped to the map.
    fn shift<R: Rng + ?Sized>(placement: &Placement, step: f64, rng: &mut R) -> Move {
        let depot = index(rng, DEPOTS);
        let position = placement.layout().depots[depot];
        let offset: [f64; 2] = core::array::from_fn(|axis| {
            let target = (position[axis] + step * symmetric(rng)).clamp(0.0, MAP);

            target - position[axis]
        });

        Move::Shift { depot, offset }
    }

    /// A reassignment of a random customer to a random other depot.
    fn reassign<R: Rng + ?Sized>(placement: &Placement, rng: &mut R) -> Move {
        let customer = index(rng, CUSTOMERS);
        let from = placement.layout().assignment[customer];
        let to = (from + 1 + index(rng, DEPOTS - 1)) % DEPOTS;

        Move::Reassign { customer, to }
    }
}

impl Proposal<Placement> for Moves {
    fn propose<R: Rng + ?Sized>(&mut self, placement: &Placement, rng: &mut R) -> Move {
        self.propose_at(placement, 2.0 * MAX_STEP, rng)
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        placement: &Placement,
        temperature: f64,
        rng: &mut R,
    ) -> Move {
        if rng.next_u32() & 1 == 0 {
            Self::reassign(placement, rng)
        } else {
            Self::shift(
                placement,
                (0.5 * temperature).clamp(MIN_STEP, MAX_STEP),
                rng,
            )
        }
    }
}
