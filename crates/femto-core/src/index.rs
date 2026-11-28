//! The integer types connectivity and sparse structures may be stored in.

use core::fmt::Debug;

/// An unsigned integer that stores a node, row or entry index.
///
/// Implemented for `u16`, `u32` and `usize`. Meshes and sparse matrices are generic over it
/// so that a small problem on a microcontroller can keep its connectivity in 16-bit
/// indices.
pub trait Index: Copy + Ord + Debug + Default {
    /// Widens the index to `usize`.
    ///
    /// On a target whose `usize` is narrower than the index type, values that do not fit
    /// become `usize::MAX`, which every bounds check then rejects.
    #[must_use]
    fn to_usize(self) -> usize;

    /// Narrows a `usize` to the index type, or returns `None` if it does not fit.
    #[must_use]
    fn from_usize(value: usize) -> Option<Self>;
}

/// Implements [`Index`] for an unsigned integer type through its checked conversions.
macro_rules! impl_index {
    ($($integer:ty),*) => {$(
        impl Index for $integer {
            fn to_usize(self) -> usize {
                usize::try_from(self).unwrap_or(usize::MAX)
            }

            fn from_usize(value: usize) -> Option<Self> {
                Self::try_from(value).ok()
            }
        }
    )*};
}

impl_index!(u16, u32, usize);

#[cfg(test)]
mod tests {
    use super::Index;

    /// Values round-trip, and values that do not fit are refused.
    #[test]
    fn conversions_are_checked() {
        assert_eq!(7_u16.to_usize(), 7);
        assert_eq!(u32::from_usize(70_000), Some(70_000));
        assert_eq!(u16::from_usize(70_000), None);
        assert_eq!(usize::from_usize(usize::MAX), Some(usize::MAX));
    }
}
