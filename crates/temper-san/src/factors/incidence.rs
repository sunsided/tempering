//! The index from variables to the factors that mention them.

use crate::Error;

use crate::factors::Factor;

/// For each variable, the list of factors that have it in their scope.
///
/// This is what turns "one variable changed" into "these factors must be re-evaluated".
/// The index is stored in compressed rows in two caller-provided buffers and is built once,
/// in two passes over the factors and without allocation.
///
/// # Buffer sizes
///
/// - `offsets`: the number of variables plus one.
/// - `entries`: one per factor per *distinct* variable in its scope; the sum of all scope
///   lengths is always enough.
///
/// Both may be larger than needed. [`build`](Self::build) reports the exact requirement if
/// one is too small.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Incidence<'a> {
    /// Start of each variable's factor list in `entries`; one more entry than variables.
    offsets: &'a [u32],
    /// Factor indices, grouped by variable and ascending within each group.
    entries: &'a [u32],
}

impl<'a> Incidence<'a> {
    /// Builds the index for `factors` over `variables` variables.
    ///
    /// # Errors
    ///
    /// - [`Error::WorkspaceTooSmall`] if `offsets` or `entries` is too short, with the
    ///   required and the provided length.
    /// - [`Error::InvalidParameter`] if a factor names a variable that does not exist, if
    ///   the number of factors or of entries does not fit into 32 bits, or if `variables`
    ///   is `usize::MAX`.
    pub fn build<V, F: Factor<V>>(
        factors: &[F],
        variables: usize,
        offsets: &'a mut [u32],
        entries: &'a mut [u32],
    ) -> Result<Self, Error> {
        let rows = variables.checked_add(1).ok_or(Error::InvalidParameter)?;
        let offsets = prefix(offsets, rows)?;

        if u32::try_from(factors.len()).is_err() {
            return Err(Error::InvalidParameter);
        }

        let total = count_per_variable(factors, offsets)?;
        let entries = prefix(entries, total)?;

        fill_entries(factors, offsets, entries);

        Ok(Self { offsets, entries })
    }

    /// Returns the indices of the factors that mention `variable`, in ascending order.
    ///
    /// Empty for a variable no factor mentions and for an index beyond the last variable.
    #[must_use]
    pub fn factors_of(&self, variable: usize) -> &'a [u32] {
        let bounds = (self.offsets.get(variable), self.offsets.get(variable + 1));
        let (Some(&start), Some(&end)) = bounds else {
            return &[];
        };

        self.entries
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }

    /// Returns `true` if every entry is the index of one of `factors` factors.
    pub(crate) fn fits(&self, factors: usize) -> bool {
        self.entries.iter().all(|&entry| (entry as usize) < factors)
    }

    /// Returns the number of variables the index covers.
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns the total number of entries: the sum of the distinct scope sizes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no factor mentions any variable.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Returns the first `required` elements of a caller-provided buffer.
///
/// Fails with [`Error::WorkspaceTooSmall`] if the buffer is shorter than that.
fn prefix(buffer: &mut [u32], required: usize) -> Result<&mut [u32], Error> {
    let provided = buffer.len();

    buffer
        .get_mut(..required)
        .ok_or(Error::WorkspaceTooSmall { required, provided })
}

/// Returns the scope of a factor with repeated variables removed, as an iterator.
///
/// A variable counts at its first position in the scope only.
fn distinct_scope(scope: &[usize]) -> impl Iterator<Item = usize> + '_ {
    scope
        .iter()
        .enumerate()
        .filter(|&(position, variable)| !scope[..position].contains(variable))
        .map(|(_, &variable)| variable)
}

/// First pass: counts the factors of each variable and turns the counts into offsets.
///
/// On return `offsets[v]` is where the list of variable `v` starts and the last entry is
/// the total number of entries, which is also returned.
fn count_per_variable<V, F: Factor<V>>(factors: &[F], offsets: &mut [u32]) -> Result<usize, Error> {
    offsets.fill(0);

    for factor in factors {
        for variable in distinct_scope(factor.scope()) {
            // Counting into the next slot leaves room to shift the sums into place below.
            let slot = offsets
                .get_mut(variable + 1)
                .ok_or(Error::InvalidParameter)?;
            *slot = slot.checked_add(1).ok_or(Error::InvalidParameter)?;
        }
    }

    let mut total = 0_u32;

    for slot in offsets.iter_mut() {
        total = total.checked_add(*slot).ok_or(Error::InvalidParameter)?;
        *slot = total;
    }

    Ok(total as usize)
}

/// Second pass: writes each factor index into the lists of its variables.
///
/// Uses `offsets` as write cursors and restores it afterwards. Factors are visited in
/// ascending order, so every list ends up ascending.
fn fill_entries<V, F: Factor<V>>(factors: &[F], offsets: &mut [u32], entries: &mut [u32]) {
    for (index, factor) in (0_u32..).zip(factors) {
        for variable in distinct_scope(factor.scope()) {
            let cursor = offsets[variable];
            entries[cursor as usize] = index;
            offsets[variable] = cursor + 1;
        }
    }

    // Every cursor now sits at the start of the next list: shift them back by one row.
    offsets.copy_within(..offsets.len() - 1, 1);
    offsets[0] = 0;
}

#[cfg(test)]
mod tests {
    use crate::Error;

    use super::Incidence;
    use crate::factors::{Factor, View};

    /// A factor over a fixed list of variables with an energy of zero.
    struct Over(&'static [usize]);

    impl Factor<u8> for Over {
        type Energy = i32;

        fn scope(&self) -> &[usize] {
            self.0
        }

        fn energy(&self, _values: &View<'_, u8>) -> i32 {
            0
        }
    }

    /// Every variable lists exactly the factors that mention it, in ascending order.
    #[test]
    fn index_lists_the_factors_of_each_variable() {
        let factors = [Over(&[0, 2]), Over(&[2]), Over(&[3, 0, 3]), Over(&[])];
        let mut offsets = [9_u32; 8];
        let mut entries = [9_u32; 8];
        let incidence = Incidence::build(&factors, 5, &mut offsets, &mut entries).unwrap();

        assert_eq!(incidence.factors_of(0), [0, 2]);
        assert_eq!(incidence.factors_of(1), [0_u32; 0]);
        assert_eq!(incidence.factors_of(2), [0, 1]);
        assert_eq!(incidence.factors_of(3), [2]);
        assert_eq!(incidence.factors_of(4), [0_u32; 0]);
        assert_eq!(incidence.factors_of(5), [0_u32; 0]);
        assert_eq!(incidence.variables(), 5);
        assert_eq!(incidence.len(), 5);
        assert!(!incidence.is_empty());
    }

    /// Buffers that are too short are reported with the exact requirement.
    #[test]
    fn short_buffers_are_reported() {
        let factors = [Over(&[0, 1]), Over(&[1, 2])];

        assert_eq!(
            Incidence::build(&factors, 3, &mut [0; 3], &mut [0; 4]),
            Err(Error::WorkspaceTooSmall {
                required: 4,
                provided: 3
            })
        );
        assert_eq!(
            Incidence::build(&factors, 3, &mut [0; 4], &mut [0; 3]),
            Err(Error::WorkspaceTooSmall {
                required: 4,
                provided: 3
            })
        );
        assert!(Incidence::build(&factors, 3, &mut [0; 4], &mut [0; 4]).is_ok());
    }

    /// A scope that names a missing variable is refused.
    #[test]
    fn unknown_variables_are_refused() {
        let factors = [Over(&[0, 3])];

        assert_eq!(
            Incidence::build(&factors, 3, &mut [0; 4], &mut [0; 4]),
            Err(Error::InvalidParameter)
        );
    }

    /// A variable count whose row count would overflow is refused instead of panicking.
    #[test]
    fn overflowing_variable_count_is_refused() {
        let factors: [Over; 0] = [];

        assert_eq!(
            Incidence::build(&factors, usize::MAX, &mut [0; 4], &mut []),
            Err(Error::InvalidParameter)
        );
    }

    /// A graph without factors has an empty index.
    #[test]
    fn empty_graph_has_an_empty_index() {
        let factors: [Over; 0] = [];
        let mut offsets = [7; 3];
        let incidence = Incidence::build(&factors, 2, &mut offsets, &mut []).unwrap();

        assert!(incidence.is_empty());
        assert_eq!(incidence.factors_of(1), [0_u32; 0]);
    }
}
