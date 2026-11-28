//! The move of a QUBO state: up to four variables flipped at once.

/// The largest number of variables one [`Move`] flips.
const CAPACITY: usize = 4;

/// A set of up to four distinct variables that are flipped together.
///
/// One variable is the classic single-bit flip. Two variables move the set bit of an
/// exactly-one group to another member, and four exchange the choices of two groups; see
/// [`Moves`](crate::qubo::Moves). Flipping the same set again restores the state, so a move is
/// its own undo.
///
/// # Examples
///
/// ```
/// use temper_san::qubo::Move;
///
/// assert_eq!(Move::flip(3).variables(), [3]);
/// assert_eq!(Move::of(&[1, 4]).map(|m| m.variables().len()), Some(2));
///
/// // A variable cannot be flipped twice in one move.
/// assert_eq!(Move::of(&[1, 4, 1]), None);
/// assert!(Move::NONE.variables().is_empty());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move {
    /// The variables to flip; only the first `len` entries count, the rest are zero.
    variables: [usize; CAPACITY],
    /// The number of variables to flip. At most [`CAPACITY`].
    len: u8,
}

impl Move {
    /// The move that flips nothing. Its energy change is zero.
    pub const NONE: Self = Self {
        variables: [0; CAPACITY],
        len: 0,
    };

    /// Creates the move that flips `variable` only.
    #[must_use]
    pub const fn flip(variable: usize) -> Self {
        Self {
            variables: [variable, 0, 0, 0],
            len: 1,
        }
    }

    /// Creates the move that flips each of `variables`.
    ///
    /// Returns `None` for more than four variables and if a variable occurs twice.
    #[must_use]
    pub fn of(variables: &[usize]) -> Option<Self> {
        if variables.len() > CAPACITY || has_repeats(variables) {
            return None;
        }

        let mut change = Self::NONE;
        change.variables[..variables.len()].copy_from_slice(variables);
        change.len = u8::try_from(variables.len()).ok()?;

        Some(change)
    }

    /// Returns the variables this move flips.
    #[must_use]
    pub fn variables(&self) -> &[usize] {
        &self.variables[..usize::from(self.len)]
    }
}

impl From<usize> for Move {
    /// Creates the move that flips `variable` only.
    fn from(variable: usize) -> Self {
        Self::flip(variable)
    }
}

/// Returns `true` if a value occurs more than once in `values`.
fn has_repeats(values: &[usize]) -> bool {
    values
        .iter()
        .enumerate()
        .any(|(index, value)| values[..index].contains(value))
}

#[cfg(test)]
mod tests {
    use super::Move;

    /// A move holds up to four distinct variables, in the order given.
    #[test]
    fn a_move_holds_up_to_four_distinct_variables() {
        assert_eq!(Move::of(&[]), Some(Move::NONE));
        assert_eq!(Move::of(&[5]), Some(Move::flip(5)));
        assert_eq!(Move::from(5), Move::flip(5));
        assert_eq!(
            Move::of(&[7, 2, 9, 0]).as_ref().map(Move::variables),
            Some([7, 2, 9, 0].as_slice())
        );

        assert_eq!(Move::of(&[1, 2, 3, 4, 5]), None);
        assert_eq!(Move::of(&[1, 2, 1]), None);
        assert_eq!(Move::of(&[0, 0]), None);
    }
}
