//! The union of two factor lists.

use core::cmp::Ordering;

/// Iterates over the factor indices of two ascending lists, each index once, ascending.
///
/// The two lists are the factors of the two variables a swap touches. A factor that
/// mentions both variables is in both lists and must still be evaluated once only,
/// otherwise its energy change would be counted twice.
#[derive(Debug, Clone)]
pub(super) struct Affected<'a> {
    /// What is left of the first list.
    left: &'a [u32],
    /// What is left of the second list.
    right: &'a [u32],
}

impl<'a> Affected<'a> {
    /// Creates the union of two lists that are each strictly ascending.
    pub(super) const fn new(left: &'a [u32], right: &'a [u32]) -> Self {
        Self { left, right }
    }
}

impl Iterator for Affected<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        let order = match (self.left.first(), self.right.first()) {
            (None, None) => return None,
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (Some(left), Some(right)) => left.cmp(right),
        };

        let (from_left, from_right) = (order.is_le(), order.is_ge());
        let next = if from_left {
            self.left[0]
        } else {
            self.right[0]
        };

        self.left = &self.left[usize::from(from_left)..];
        self.right = &self.right[usize::from(from_right)..];

        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::Affected;

    /// Collects the union of two lists into a fixed buffer and returns the used part.
    fn union(left: &[u32], right: &[u32]) -> ([u32; 8], usize) {
        let mut out = [0; 8];
        let mut len = 0;

        for index in Affected::new(left, right) {
            out[len] = index;
            len += 1;
        }

        (out, len)
    }

    /// Shared indices appear once and the result stays ascending.
    #[test]
    fn union_is_ascending_and_distinct() {
        let (out, len) = union(&[1, 4, 6, 9], &[0, 4, 9, 12]);

        assert_eq!(out[..len], [0, 1, 4, 6, 9, 12]);
    }

    /// An empty side leaves the other list unchanged.
    #[test]
    fn empty_sides_are_neutral() {
        assert_eq!(union(&[2, 3], &[]), ([2, 3, 0, 0, 0, 0, 0, 0], 2));
        assert_eq!(union(&[], &[5]), ([5, 0, 0, 0, 0, 0, 0, 0], 1));
        assert_eq!(union(&[], &[]).1, 0);
    }
}
