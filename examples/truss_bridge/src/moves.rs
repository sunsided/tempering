//! The proposal kernel: change one member's section or nudge one joint.

use rand_core::Rng;
use temper_san::Proposal;

use crate::bridge::Bridge;
use crate::catalog::{SECTIONS, Section};
use crate::design::{Design, Move};
use crate::layout::{COLUMNS, MAX_OFFSET, MEMBERS, MOVABLE};

/// Out of ten proposals, how many move a joint. The others change a member.
const SHIFTS_IN_TEN: u32 = 3;

/// The four unit steps a joint can take.
const DIRECTIONS: [[i8; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];

/// Draws a number below `bound` from `rng`.
///
/// Uses the upper half of a 64-bit product, which avoids the division of a modulo. The
/// deviation from uniform is below `bound / 2^32` and irrelevant for the bounds of this
/// module.
fn below<R: Rng + ?Sized>(rng: &mut R, bound: u32) -> u32 {
    let scaled = (u64::from(rng.next_u32()) * u64::from(bound)) >> 32;

    u32::try_from(scaled).expect("a 64-bit product shifted by 32 bits fits 32 bits")
}

/// Draws an index below `bound` from `rng`.
fn index_below<R: Rng + ?Sized>(rng: &mut R, bound: usize) -> usize {
    let bound = u32::try_from(bound).expect("the layout has far fewer than 2^32 items");

    below(rng, bound) as usize
}

/// The symmetric move generator of the bridge.
///
/// Seven of ten proposals pick a member uniformly and give it one of the six *other*
/// sections, which adds the member, removes it, or changes its material or cross-section
/// class. Three of ten pick a movable joint and one of four directions and move the joint
/// by one step.
///
/// A step that would leave the allowed range is proposed as a move that changes nothing.
/// That keeps the kernel symmetric: from every design, each neighbor is proposed with the
/// same probability as the way back, so plain Metropolis acceptance is correct. Wrap the
/// generator in [`Symmetric`](temper_san::Symmetric) to hand it to the annealer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Redesign;

impl Redesign {
    /// Draws a member and a section different from the one it has.
    fn resection<R: Rng + ?Sized>(design: &Design, rng: &mut R) -> Move {
        let member = index_below(rng, MEMBERS);
        let skip = 1 + below(rng, u32::from(SECTIONS) - 1);
        let code = (u32::from(design.section(member).code()) + skip) % u32::from(SECTIONS);
        let section = u8::try_from(code)
            .ok()
            .and_then(Section::from_code)
            .expect("a value reduced modulo SECTIONS is a section code");

        Move::resection(member, section).expect("the member index was drawn below MEMBERS")
    }

    /// Draws a movable joint and a unit step for it.
    fn shift<R: Rng + ?Sized>(design: &Design, rng: &mut R) -> Move {
        // Movable joints are all joints after the deck row.
        let node = COLUMNS + index_below(rng, MOVABLE);
        let [dx, dy] = DIRECTIONS[index_below(rng, DIRECTIONS.len())];
        let [x, y] = design.offset(node);
        let target = [x + dx, y + dy];
        let in_range = target.iter().all(|component| component.abs() <= MAX_OFFSET);
        let offset = if in_range { target } else { [x, y] };

        Move::shift(node, offset).expect("the joint is movable and the offset is in range")
    }
}

impl Proposal<Bridge> for Redesign {
    fn propose<R: Rng + ?Sized>(&mut self, bridge: &Bridge, rng: &mut R) -> Move {
        if below(rng, 10) < SHIFTS_IN_TEN {
            Self::shift(bridge.design(), rng)
        } else {
            Self::resection(bridge.design(), rng)
        }
    }
}

#[cfg(test)]
mod tests {
    use temper_san::rng::Xoshiro256PlusPlus;

    use super::*;
    use crate::layout::is_movable;
    use crate::objective::Weights;

    /// The kernel proposes about three shifts in ten, all of them valid.
    #[test]
    fn proposals_are_valid_and_of_both_kinds() {
        let bridge = Bridge::new(Design::ground_structure(), Weights::default()).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut shifts = 0;

        for _ in 0..2_000 {
            match Redesign.propose(&bridge, &mut rng) {
                Move::Shift { node, offset } => {
                    assert!(is_movable(node));
                    assert_eq!(offset[0].abs() + offset[1].abs(), 1);
                    shifts += 1;
                }
                Move::Resection { member, section } => {
                    assert!(member < MEMBERS);
                    assert_ne!(section, bridge.design().section(member));
                }
            }
        }

        assert!((500..700).contains(&shifts), "{shifts} shifts in 2000");
    }

    /// A joint at the corner of its range is never proposed beyond it.
    #[test]
    fn steps_stop_at_the_range() {
        let mut design = Design::ground_structure();
        let corner = Move::shift(COLUMNS, [MAX_OFFSET, MAX_OFFSET]).unwrap();
        design.apply(&corner);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);

        for _ in 0..500 {
            let Move::Shift { offset, .. } = Redesign::shift(&design, &mut rng) else {
                unreachable!("shift proposes shifts");
            };

            assert!(offset[0].abs() <= MAX_OFFSET && offset[1].abs() <= MAX_OFFSET);
        }
    }

    /// Drawing below seven reaches every value.
    #[test]
    fn below_covers_its_range() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let mut seen = [false; 7];

        for _ in 0..500 {
            seen[index_below(&mut rng, 7)] = true;
        }

        assert_eq!(seen, [true; 7]);
    }
}
