//! [`Layout`]: the rectangles of an atlas, ready to draw.

use rectangle_packing::{Atlas, Placement, RECTS};

/// One rectangle as a renderer needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rect {
    /// Left edge in atlas pixels; zero is the left edge of the atlas.
    pub x: u32,
    /// Top edge in atlas pixels; zero is the top edge of the atlas.
    pub y: u32,
    /// Width in pixels, after rotation.
    pub width: u32,
    /// Height in pixels, after rotation.
    pub height: u32,
    /// Whether the rectangle is turned by 90 degrees from its original orientation.
    pub rotated: bool,
    /// Whether the rectangle overlaps another one.
    pub overlapping: bool,
    /// Whether the rectangle reaches past the atlas edge.
    pub overflowing: bool,
}

/// The [`RECTS`] rectangles of one layout, indexed like the atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// The rectangles; index `i` is rectangle `i` of the atlas.
    pub rects: [Rect; RECTS],
}

impl Layout {
    /// Builds the layout of `placements` with the rectangle sizes of `atlas`.
    ///
    /// Overlaps are found by testing all 2016 pairs, which is fine once per frame; the
    /// annealer itself never needs this.
    #[must_use]
    pub fn of(atlas: &Atlas, placements: &[Placement; RECTS]) -> Self {
        let footprints = core::array::from_fn::<_, RECTS, _>(|rect| {
            placements[rect].footprint(atlas.sizes()[rect])
        });
        let mut rects = core::array::from_fn(|rect| {
            let footprint = footprints[rect];

            Rect {
                x: footprint.left,
                y: footprint.top,
                width: footprint.right - footprint.left,
                height: footprint.bottom - footprint.top,
                rotated: placements[rect].rotated,
                overlapping: false,
                overflowing: footprint.overflow() > 0,
            }
        });

        for first in 0..RECTS {
            for second in first + 1..RECTS {
                if footprints[first].overlap(footprints[second]) > 0 {
                    rects[first].overlapping = true;
                    rects[second].overlapping = true;
                }
            }
        }

        Self { rects }
    }

    /// Returns the number of rectangles that overlap another one.
    #[must_use]
    pub fn overlapping(&self) -> usize {
        self.rects.iter().filter(|rect| rect.overlapping).count()
    }
}
