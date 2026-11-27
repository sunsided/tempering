//! Integer geometry of axis-aligned rectangles on the atlas.

use crate::ATLAS;

/// The unrotated extent of one rectangle, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Size {
    /// Width in pixels before rotation. Positive.
    pub width: u16,
    /// Height in pixels before rotation. Positive.
    pub height: u16,
}

impl Size {
    /// Creates a size from a width and a height in pixels.
    #[must_use]
    pub const fn new(width: u16, height: u16) -> Self {
        Self { width, height }
    }

    /// Returns the size with width and height exchanged, as after a quarter turn.
    #[must_use]
    pub const fn transposed(self) -> Self {
        Self::new(self.height, self.width)
    }

    /// Returns the covered area in square pixels.
    #[must_use]
    pub const fn area(self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

/// Where one rectangle sits: its top-left corner and whether it is turned by 90 degrees.
///
/// Any value is a legal placement. A rectangle that reaches past the atlas is not an error;
/// it is charged by the overflow penalty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Placement {
    /// Horizontal pixel position of the left edge.
    pub x: u16,
    /// Vertical pixel position of the top edge.
    pub y: u16,
    /// Whether width and height are exchanged.
    pub rotated: bool,
}

impl Placement {
    /// Creates an unrotated placement with its top-left corner at `(x, y)`.
    #[must_use]
    pub const fn at(x: u16, y: u16) -> Self {
        Self {
            x,
            y,
            rotated: false,
        }
    }

    /// Returns this position with the rotation flag of `other`.
    #[must_use]
    pub const fn with_rotation_of(self, other: Self) -> Self {
        Self {
            rotated: other.rotated,
            ..self
        }
    }

    /// Returns the pixels a rectangle of `size` covers when placed here.
    #[must_use]
    pub const fn footprint(self, size: Size) -> Footprint {
        let size = if self.rotated {
            size.transposed()
        } else {
            size
        };

        let left = self.x as u32;
        let top = self.y as u32;

        Footprint {
            left,
            top,
            right: left + size.width as u32,
            bottom: top + size.height as u32,
        }
    }
}

/// The half-open pixel region `[left, right) x [top, bottom)` a placed rectangle covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    /// First covered column.
    pub left: u32,
    /// First covered row.
    pub top: u32,
    /// One past the last covered column. Greater than [`left`](Self::left).
    pub right: u32,
    /// One past the last covered row. Greater than [`top`](Self::top).
    pub bottom: u32,
}

impl Footprint {
    /// Returns the covered area in square pixels.
    #[must_use]
    pub const fn area(self) -> u64 {
        (self.right - self.left) as u64 * (self.bottom - self.top) as u64
    }

    /// Returns the area this footprint shares with `other`, zero if they only touch.
    #[must_use]
    pub fn overlap(self, other: Self) -> u64 {
        let width = shared_length(self.left, self.right, other.left, other.right);
        let height = shared_length(self.top, self.bottom, other.top, other.bottom);

        u64::from(width) * u64::from(height)
    }

    /// Returns the area of this footprint that lies outside the atlas.
    #[must_use]
    pub fn overflow(self) -> u64 {
        let inside_width = self.right.min(ATLAS).saturating_sub(self.left);
        let inside_height = self.bottom.min(ATLAS).saturating_sub(self.top);

        self.area() - u64::from(inside_width) * u64::from(inside_height)
    }
}

/// Returns the length of the intersection of the intervals `[a0, a1)` and `[b0, b1)`.
fn shared_length(a0: u32, a1: u32, b0: u32, b1: u32) -> u32 {
    a1.min(b1).saturating_sub(a0.max(b0))
}
