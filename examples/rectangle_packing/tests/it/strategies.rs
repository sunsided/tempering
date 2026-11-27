//! Generators for random layouts and random moves.

use proptest::prelude::{Just, Strategy, any, prop_oneof};
use rand_core::Rng;
use rectangle_packing::{Atlas, Move, Mover, RECTS, SplitMix64};
use temper_san::{Proposal, ReversibleProblem};

/// Bound of the coordinates generated translations use: twice the atlas edge, to exercise
/// overflow.
const FAR: u16 = 2048;

/// Generates layouts between fully scattered and partly settled.
///
/// A scattered layout is dense with overlaps and overflows. Applying a number of kernel
/// moves on top of it reaches rotated rectangles and positions next to the atlas edge.
pub fn atlases() -> impl Strategy<Value = Atlas> {
    (any::<u64>(), 0..256_usize).prop_map(|(seed, warm_up)| {
        let mut rng = SplitMix64::new(seed);
        let mut atlas = Atlas::scattered(&mut rng);

        for _ in 0..warm_up {
            let mv = Mover.propose(&atlas, &mut rng);
            let _undo = atlas.apply(&mv, atlas.evaluate(&mv).delta);
        }

        atlas
    })
}

/// Generates every kind of move, including ones the kernel never proposes.
///
/// Translations may target positions far outside the atlas and swaps may name the same
/// rectangle twice; the problem has to evaluate both correctly.
pub fn moves() -> impl Strategy<Value = Move> {
    prop_oneof![
        (rects(), 0..FAR, 0..FAR).prop_map(|(rect, x, y)| Move::Translate { rect, x, y }),
        (rects(), nearby(), nearby()).prop_map(|(rect, x, y)| Move::Translate { rect, x, y }),
        rects().prop_map(|rect| Move::Rotate { rect }),
        (rects(), rects()).prop_map(|(a, b)| Move::Swap { a, b }),
    ]
}

/// Generates a rectangle index.
fn rects() -> impl Strategy<Value = usize> {
    0..RECTS
}

/// Generates coordinates around the atlas edge, where overflow starts.
fn nearby() -> impl Strategy<Value = u16> {
    prop_oneof![Just(0), 860..1030_u16]
}

/// Draws `count` moves from the example's own kernel for the current layout.
pub fn kernel_moves<R: Rng>(atlas: &Atlas, rng: &mut R, count: usize) -> Vec<Move> {
    (0..count).map(|_| Mover.propose(atlas, rng)).collect()
}
