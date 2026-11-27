//! Iteration over the set bits of a mask, the allocation-free stand-in for a small set.

/// An iterator over the positions of the set bits of a 64-bit mask, lowest first.
///
/// Room sets (32 bits) and corridor sets (up to 64 bits) are both stored as masks, so a
/// "list of neighbors" costs one machine word and no memory management.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bits(u64);

impl Bits {
    /// Iterates over the set bits of `mask`.
    #[must_use]
    pub const fn of(mask: u64) -> Self {
        Self(mask)
    }

    /// Iterates over the set bits of a 32-bit room mask.
    #[must_use]
    pub const fn of_rooms(mask: u32) -> Self {
        Self(mask as u64)
    }
}

impl Iterator for Bits {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }

        let position = self.0.trailing_zeros();
        self.0 &= self.0 - 1;

        Some(position as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::Bits;

    /// Bits come out in ascending order and the empty mask yields nothing.
    #[test]
    fn yields_set_positions_in_ascending_order() {
        let mut positions = [usize::MAX; 4];

        for (slot, position) in positions.iter_mut().zip(Bits::of(0b1000_0101 | 1 << 63)) {
            *slot = position;
        }

        assert_eq!(positions, [0, 2, 7, 63]);
        assert_eq!(Bits::of(0).next(), None);
    }
}
