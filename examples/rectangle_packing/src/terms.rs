//! The three terms the energy is made of.

/// Energy charged per square pixel that two rectangles share.
///
/// Both penalties have to outweigh what a violation can gain: letting a rectangle sink `d`
/// pixels into a neighbor or over the atlas edge shrinks the bounding box by at most
/// `d * 1024` square pixels, while it costs `d` times the shorter side of the rectangle
/// (at least [`MIN_SIDE`](crate::MIN_SIDE)) in penalty area.
pub const OVERLAP_WEIGHT: u64 = 128;

/// Energy charged per square pixel of a rectangle that lies outside the atlas.
pub const OVERFLOW_WEIGHT: u64 = 128;

/// The energy of a layout, split into its terms. All values are in square pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Terms {
    /// Area shared by pairs of rectangles, summed over all pairs. Zero in a valid layout.
    pub overlap: u64,
    /// Area of all rectangles outside the atlas. Zero in a valid layout.
    pub overflow: u64,
    /// Area of the smallest box anchored at the atlas origin that contains every rectangle.
    pub bounding_area: u64,
}

impl Terms {
    /// Returns `true` if no rectangle overlaps another or leaves the atlas.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.overlap == 0 && self.overflow == 0
    }

    /// Returns the weighted sum the annealer minimizes.
    ///
    /// The value is an integer below 2^53 for every layout this example can represent, so
    /// it is exact as an `f64` and sums of deltas never drift.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let total =
            OVERLAP_WEIGHT * self.overlap + OVERFLOW_WEIGHT * self.overflow + self.bounding_area;

        exact(total)
    }
}

/// The change of each energy term that a move would cause, in square pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TermsDelta {
    /// Change of [`Terms::overlap`].
    pub overlap: i64,
    /// Change of [`Terms::overflow`].
    pub overflow: i64,
    /// Change of [`Terms::bounding_area`].
    pub bounding_area: i64,
}

impl TermsDelta {
    /// Returns the weighted change of the energy.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let overlap = signed(OVERLAP_WEIGHT) * self.overlap;
        let overflow = signed(OVERFLOW_WEIGHT) * self.overflow;
        let total = overlap + overflow + self.bounding_area;
        let magnitude = exact(total.unsigned_abs());

        if total < 0 { -magnitude } else { magnitude }
    }
}

/// Converts an energy to `f64`, which is exact because energies stay below 2^53.
fn exact(energy: u64) -> f64 {
    debug_assert!(
        energy < 1 << 53,
        "energy exceeds the exact integer range of f64"
    );

    #[expect(
        clippy::cast_precision_loss,
        reason = "energies stay below 2^53, where every integer is representable"
    )]
    let value = energy as f64;

    value
}

/// Returns `after - before` for two areas.
pub(crate) const fn difference(after: u64, before: u64) -> i64 {
    signed(after) - signed(before)
}

/// Reinterprets an area or weight as a signed value; both stay far below 2^63.
const fn signed(value: u64) -> i64 {
    debug_assert!(value < 1 << 62, "value exceeds the range areas can reach");

    #[expect(
        clippy::cast_possible_wrap,
        reason = "areas and weights stay far below 2^63"
    )]
    let value = value as i64;

    value
}
