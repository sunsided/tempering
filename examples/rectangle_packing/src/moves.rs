//! The moves of the packing problem and the kernel that proposes them.

use rand_core::Rng;
use temper_san::Proposal;

use crate::{ATLAS, Atlas, Placement, RECTS};

/// One local change to the layout.
///
/// Rectangle indices must be below [`RECTS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Move {
    /// Puts the top-left corner of `rect` at `(x, y)` and keeps its rotation.
    Translate {
        /// The rectangle to move.
        rect: usize,
        /// New pixel position of its left edge.
        x: u16,
        /// New pixel position of its top edge.
        y: u16,
    },
    /// Turns `rect` by 90 degrees around its top-left corner.
    Rotate {
        /// The rectangle to turn.
        rect: usize,
    },
    /// Exchanges the top-left corners of two rectangles; each keeps its rotation.
    ///
    /// Swapping a rectangle with itself changes nothing.
    Swap {
        /// The first rectangle.
        a: usize,
        /// The second rectangle.
        b: usize,
    },
}

/// The rectangles a move changes, with the placement each of them ends up at.
///
/// A move changes at most two rectangles. That bound is what makes delta evaluation, undo
/// tokens and the bounding-box tracker fixed-size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Changes {
    /// Number of valid entries in [`entries`](Self::entries).
    len: usize,
    /// The changed rectangles and their new placements; distinct rectangles.
    entries: [(usize, Placement); 2],
}

impl Changes {
    /// A change set that leaves the layout as it is.
    pub(crate) const NONE: Self = Self {
        len: 0,
        entries: [(0, Placement::at(0, 0)); 2],
    };

    /// Creates a change set for a single rectangle.
    pub(crate) const fn one(rect: usize, to: Placement) -> Self {
        Self {
            len: 1,
            entries: [(rect, to), (0, Placement::at(0, 0))],
        }
    }

    /// Creates a change set for two distinct rectangles.
    pub(crate) const fn two(first: (usize, Placement), second: (usize, Placement)) -> Self {
        Self {
            len: 2,
            entries: [first, second],
        }
    }

    /// Replaces the placement of the entry in `slot`, keeping its rectangle.
    pub(crate) const fn set_placement(&mut self, slot: usize, placement: Placement) {
        self.entries[slot].1 = placement;
    }

    /// Returns the changed rectangles with their new placements.
    #[must_use]
    pub fn as_slice(&self) -> &[(usize, Placement)] {
        &self.entries[..self.len]
    }
}

/// How far the short-range translation reaches along each axis, in pixels.
const NUDGE_REACH: u32 = 4;

/// How far the mid-range translation reaches along each axis, in pixels.
const SHIFT_REACH: u32 = 48;

/// Proposes translations, rotations and swaps, each for uniformly chosen rectangles.
///
/// One in ten proposals is a rotation and one in ten a swap. The rest are translations: half
/// of them nudge a rectangle by up to 4 pixels per axis, the others shift it by up to 48
/// pixels or, rarely, drop it anywhere in the atlas.
///
/// # Symmetry
///
/// Every component is its own inverse or draws offsets from a distribution that is symmetric
/// around zero, so the kernel is symmetric and can be wrapped in
/// [`Symmetric`](temper_san::Symmetric). A translation whose target would leave the atlas is
/// turned into one that stays in place rather than being clamped to the edge, because
/// clamping would make edge positions more likely to be proposed than to be left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mover;

impl Proposal<Atlas> for Mover {
    fn propose<R: Rng + ?Sized>(&mut self, atlas: &Atlas, rng: &mut R) -> Move {
        let rect = below(RECTS_U32, rng) as usize;

        match below(20, rng) {
            0..=1 => Move::Rotate { rect },
            2..=3 => swap_with_other(rect, rng),
            4..=11 => translate_by(atlas, rect, NUDGE_REACH, rng),
            12..=18 => translate_by(atlas, rect, SHIFT_REACH, rng),
            _ => Move::Translate {
                rect,
                x: position(below(ATLAS, rng)),
                y: position(below(ATLAS, rng)),
            },
        }
    }
}

/// [`RECTS`] as the integer type random draws are made in.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the number of rectangles is a small constant"
)]
const RECTS_U32: u32 = RECTS as u32;

/// Draws a swap of `rect` with a uniformly chosen *other* rectangle.
fn swap_with_other<R: Rng + ?Sized>(rect: usize, rng: &mut R) -> Move {
    let offset = 1 + below(RECTS_U32 - 1, rng) as usize;

    Move::Swap {
        a: rect,
        b: (rect + offset) % RECTS,
    }
}

/// Draws a translation of `rect` by up to `reach` pixels in both directions of each axis.
///
/// If the target leaves the atlas, the rectangle stays where it is.
fn translate_by<R: Rng + ?Sized>(atlas: &Atlas, rect: usize, reach: u32, rng: &mut R) -> Move {
    let from = atlas.placements()[rect];
    let x = offset_within_atlas(from.x, reach, rng);
    let y = offset_within_atlas(from.y, reach, rng);

    match (x, y) {
        (Some(x), Some(y)) => Move::Translate { rect, x, y },
        _ => Move::Translate {
            rect,
            x: from.x,
            y: from.y,
        },
    }
}

/// Draws `coordinate + d` for a uniform `d` in `-reach..=reach`; `None` outside the atlas.
///
/// Always consumes exactly one random number, whether or not the result is usable.
fn offset_within_atlas<R: Rng + ?Sized>(coordinate: u16, reach: u32, rng: &mut R) -> Option<u16> {
    let shifted = u32::from(coordinate) + below(2 * reach + 1, rng);
    let target = shifted.checked_sub(reach)?;

    (target < ATLAS).then(|| position(target))
}

/// Converts a pixel coordinate inside the atlas to the type placements store.
fn position(pixel: u32) -> u16 {
    u16::try_from(pixel).expect("atlas coordinates fit into u16")
}

/// Draws a uniform integer in `0..bound` from one 32-bit random number.
///
/// Uses the multiply-shift reduction. Its bias is below `bound / 2^32`, which is irrelevant
/// here, and unlike rejection sampling it consumes a fixed amount of randomness.
fn below<R: Rng + ?Sized>(bound: u32, rng: &mut R) -> u32 {
    let scaled = u64::from(rng.next_u32()) * u64::from(bound);

    u32::try_from(scaled >> 32).expect("the high word of a 32 x 32 bit product fits into u32")
}
