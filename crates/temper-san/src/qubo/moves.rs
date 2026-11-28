//! The proposal of the samplers: single-bit flips, mixed with group moves.

use core::borrow::Borrow;

use crate::{Energy, Proposal};
use planning_qubo::Coefficient;
use rand_core::Rng;

use crate::qubo::flips::uniform_below;
use crate::qubo::{Flips, Groups, Model, Move, Order, QuboState};

/// The number of proposals after which the kinds of move repeat.
const CYCLE: u8 = 4;

/// Proposes single-bit flips and, on a model with [`Groups`], group moves.
///
/// On a model without groups this is exactly [`Flips`]. With groups the proposals follow
/// a fixed cycle of four: flip, reassign, flip, exchange. Without the exchange switch of
/// the groups the fourth proposal is a reassign as well.
///
/// - **Flip**: one variable, in the order of the [`Flips`].
/// - **Reassign**: a uniformly random group and a uniformly random member of it. If
///   exactly one variable of the group is set, and it is another one, the set bit moves
///   to the member. Otherwise nothing moves.
/// - **Exchange**: two different, uniformly random groups. If they have the same size and
///   exactly one set variable each, at different positions, the two trade positions.
///   Otherwise nothing moves.
///
/// A proposal that moves nothing is [`Move::NONE`]. It counts as a step like any other,
/// which is what keeps the moves reversible: which kind is proposed and which group is
/// drawn never depends on the state, and every move is undone by the same draw. Each kind
/// is therefore a symmetric kernel, and the cycle leaves the Boltzmann distribution
/// invariant under the Metropolis rule. Wrap the proposal in
/// [`Symmetric`](crate::Symmetric) to hand it to the annealer.
///
/// Groups whose state is broken (no variable set, or several) are repaired by the flips.
///
/// # Examples
///
/// ```
/// use planning_qubo::Qubo;
/// use rand_core::Rng;
/// use temper_san::qubo::{Groups, Model, Moves, QuboState};
/// use temper_san::Proposal;
/// use temper_san::rng::Xoshiro256PlusPlus;
///
/// let mut model = Model::from(&Qubo::<i64>::new(4));
/// model.set_groups(&Groups::grid(2, 2))?;
///
/// let mut state = QuboState::new(&model);
/// state.set_bits(&[true, false, false, true]);
///
/// let mut moves = Moves::in_order();
/// let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
/// let sizes: [usize; 4] =
///     core::array::from_fn(|_| moves.propose(&state, &mut rng).variables().len());
///
/// // Flip, reassign (or nothing), flip, exchange.
/// assert_eq!((sizes[0], sizes[2], sizes[3]), (1, 1, 4));
/// assert!(sizes[1] == 0 || sizes[1] == 2);
/// # Ok::<(), temper_san::qubo::GroupOutOfRange>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Moves {
    /// The single-bit flips, with the position of their sweep.
    flips: Flips,
    /// The position in the cycle of move kinds. Below [`CYCLE`].
    turn: u8,
}

impl Moves {
    /// Creates a proposal whose flips visit the variables in `order`.
    #[must_use]
    pub const fn new(order: Order) -> Self {
        Self {
            flips: Flips::new(order),
            turn: 0,
        }
    }

    /// Creates a proposal whose flips sweep the variables in index order.
    #[must_use]
    pub const fn in_order() -> Self {
        Self::new(Order::InOrder)
    }

    /// Creates a proposal whose flips pick a variable uniformly at random.
    #[must_use]
    pub const fn uniform() -> Self {
        Self::new(Order::Uniform)
    }

    /// Starts the cycle of move kinds and the sweep of the flips from the beginning.
    pub const fn restart(&mut self) {
        self.flips.restart();
        self.turn = 0;
    }

    /// Returns the next move for the assignment `bits` of a model with `groups`.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is empty, or if a group names a variable outside `bits`.
    #[inline]
    pub fn pick<R: Rng + ?Sized>(&mut self, bits: &[bool], groups: &Groups, rng: &mut R) -> Move {
        if groups.is_empty() {
            return Move::flip(self.flips.pick(bits.len(), rng));
        }

        let turn = self.turn;
        self.turn = (turn + 1) % CYCLE;

        match turn {
            0 | 2 => Move::flip(self.flips.pick(bits.len(), rng)),
            3 if groups.exchanges() => exchange(bits, groups, rng),
            _ => reassign(bits, groups, rng),
        }
    }
}

/// Returns the move of the set bit of a random group to a random member of it.
fn reassign<R: Rng + ?Sized>(bits: &[bool], groups: &Groups, rng: &mut R) -> Move {
    let group = groups.group(uniform_below(groups.len(), rng));
    let target = group[uniform_below(group.len(), rng)];

    only_set(group, bits)
        .and_then(|position| Move::of(&[group[position], target]))
        .unwrap_or(Move::NONE)
}

/// Returns the move in which two random groups trade the positions of their set bits.
fn exchange<R: Rng + ?Sized>(bits: &[bool], groups: &Groups, rng: &mut R) -> Move {
    if groups.len() < 2 {
        return Move::NONE;
    }

    let first = uniform_below(groups.len(), rng);
    let other = uniform_below(groups.len() - 1, rng);
    let second = if other >= first { other + 1 } else { other };

    trade(groups.group(first), groups.group(second), bits).unwrap_or(Move::NONE)
}

/// Returns the move after which `first` is set where `second` was and the other way
/// round, or `None` if the groups differ in size or one of them is not in an exactly-one
/// state.
fn trade(first: &[usize], second: &[usize], bits: &[bool]) -> Option<Move> {
    if first.len() != second.len() {
        return None;
    }

    let here = only_set(first, bits)?;
    let there = only_set(second, bits)?;

    Move::of(&[first[here], first[there], second[there], second[here]])
}

/// Returns the position of the only set variable of `group`, or `None` if no variable or
/// more than one is set.
fn only_set(group: &[usize], bits: &[bool]) -> Option<usize> {
    let mut set = group
        .iter()
        .enumerate()
        .filter(|&(_, &variable)| bits[variable])
        .map(|(position, _)| position);
    let first = set.next()?;

    set.next().is_none().then_some(first)
}

impl<T, M> Proposal<QuboState<T, M>> for Moves
where
    T: Coefficient + Energy,
    M: Borrow<Model<T>>,
{
    /// Returns the next move of the cycle.
    ///
    /// # Panics
    ///
    /// Panics if the model has no variables.
    fn propose<R: Rng + ?Sized>(&mut self, state: &QuboState<T, M>, rng: &mut R) -> Move {
        self.pick(state.bits(), state.model().groups(), rng)
    }
}

#[cfg(test)]
mod tests {
    use crate::rng::Xoshiro256PlusPlus;

    use super::{Moves, only_set, trade};
    use crate::qubo::{Flips, Groups, Move};

    /// Applies `change` to `bits`.
    fn apply(bits: &mut [bool], change: Move) {
        for &variable in change.variables() {
            bits[variable] = !bits[variable];
        }
    }

    /// Without groups the proposal is the flip proposal, draw for draw.
    #[test]
    fn without_groups_the_moves_are_the_flips() {
        let bits = [false; 7];

        for (mut moves, mut flips) in [
            (Moves::in_order(), Flips::in_order()),
            (Moves::uniform(), Flips::uniform()),
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
            let mut twin = rng.clone();

            for _ in 0..40 {
                assert_eq!(
                    moves.pick(&bits, &Groups::new(), &mut rng),
                    Move::flip(flips.pick(7, &mut twin))
                );
            }
        }
    }

    /// Only a group with exactly one set variable has an only set position.
    #[test]
    fn only_set_needs_exactly_one() {
        let group = [3, 1, 2];

        assert_eq!(only_set(&group, &[false, false, true, false]), Some(2));
        assert_eq!(only_set(&group, &[true, false, false, false]), None);
        assert_eq!(only_set(&group, &[false, true, true, false]), None);
    }

    /// Two groups trade positions, unless they agree, differ in size or are broken.
    #[test]
    fn a_trade_swaps_the_positions_of_two_groups() {
        let bits = [true, false, false, false, false, true];

        assert_eq!(
            trade(&[0, 1, 2], &[3, 4, 5], &bits),
            Move::of(&[0, 2, 5, 3])
        );
        assert_eq!(trade(&[0, 1, 2], &[5, 4, 3], &bits), None);
        assert_eq!(trade(&[0, 1, 2], &[4, 5], &bits), None);
        assert_eq!(trade(&[1, 2, 3], &[3, 4, 5], &bits), None);
    }

    /// Group moves keep every group of a feasible grid in its exactly-one state, and the
    /// exchange keeps the columns as well.
    #[test]
    fn group_moves_keep_a_feasible_grid_feasible() {
        let groups = Groups::grid(4, 4);
        let mut bits = [false; 16];
        for row in 0..4 {
            bits[row * 4 + row] = true;
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
        let mut moves = Moves::in_order();
        let mut exchanged = 0;

        for step in 0..400 {
            let change = moves.pick(&bits, &groups, &mut rng);

            if step % 4 == 3 {
                exchanged += usize::from(change != Move::NONE);
                apply(&mut bits, change);

                for column in 0..4 {
                    assert_eq!((0..4).filter(|row| bits[row * 4 + column]).count(), 1);
                }
            }

            for row in 0..4 {
                assert!(only_set(groups.group(row), &bits).is_some() || step % 2 == 0);
            }
        }

        assert!(exchanged > 50, "only {exchanged} of 100 exchanges moved");
    }

    /// A reassign moves the set bit inside its group, and is undone by the reverse draw.
    #[test]
    fn a_reassign_moves_the_set_bit_inside_its_group() {
        let groups = Groups::grid(2, 3).with_exchange(false);
        let start = [true, false, false, false, false, true];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
        let mut moves = Moves::in_order();
        let mut relocated = 0;

        for step in 0..200 {
            let change = moves.pick(&start, &groups, &mut rng);

            if step % 2 == 1 && change != Move::NONE {
                let mut bits = start;
                apply(&mut bits, change);
                relocated += 1;

                assert_eq!(change.variables().len(), 2);
                assert!(only_set(groups.group(0), &bits).is_some());
                assert!(only_set(groups.group(1), &bits).is_some());
            }
        }

        assert!(relocated > 40, "only {relocated} of 100 reassigns moved");

        moves.restart();
        assert_eq!(moves, Moves::in_order());
    }
}
