//! The ground structure: a grid of joints, every member that may exist, supports and loads.
//!
//! ```text
//! row 2   14 - 15 - 16 - 17 - 18 - 19 - 20      movable
//!          | X  | X  | X  | X  | X  | X  |
//! row 1    7 -  8 -  9 - 10 - 11 - 12 - 13      movable
//!          | X  | X  | X  | X  | X  | X  |
//! row 0    0 -  1 -  2 -  3 -  4 -  5 -  6      the deck
//!          ^    v    v    v    v    v    o
//!         pin        deck loads        roller
//! ```
//!
//! Everything here is a compile-time constant, so the whole example lives in fixed-size
//! arrays and never allocates.

/// Number of joints along the span.
pub const COLUMNS: usize = 7;

/// Number of joint rows. Row 0 is the deck.
pub const ROWS: usize = 3;

/// Number of joints.
pub const NODES: usize = COLUMNS * ROWS;

/// Number of displacement unknowns: a horizontal and a vertical one per joint.
pub const DOFS: usize = 2 * NODES;

/// Number of candidate members: horizontals, verticals and both diagonals of every panel.
pub const MEMBERS: usize =
    ROWS * (COLUMNS - 1) + COLUMNS * (ROWS - 1) + 2 * (COLUMNS - 1) * (ROWS - 1);

/// Number of joints the annealer may move: all joints above the deck.
pub const MOVABLE: usize = COLUMNS * (ROWS - 1);

/// Distance between neighboring grid joints, horizontally and vertically, in meters.
pub const SPACING: f64 = 2.0;

/// Distance a joint moves per offset step, in meters.
pub const NODE_STEP: f64 = 0.25;

/// Largest offset of a movable joint from its grid position, in steps along each axis.
///
/// Two neighbors that approach each other as far as they can are still
/// `SPACING - 2 * MAX_OFFSET * NODE_STEP` = 0.5 m apart, so no member can degenerate.
pub const MAX_OFFSET: i8 = 3;

/// Downward force on every interior deck joint, in newtons.
pub const DECK_LOAD: f64 = 100_000.0;

/// Returns the index of the joint in `column` and `row`.
#[must_use]
pub const fn node(column: usize, row: usize) -> usize {
    row * COLUMNS + column
}

/// Returns the column of joint `node`.
#[must_use]
pub const fn column_of(node: usize) -> usize {
    node % COLUMNS
}

/// Returns the row of joint `node`.
#[must_use]
pub const fn row_of(node: usize) -> usize {
    node / COLUMNS
}

/// Returns `true` if the annealer may move joint `node`: every joint above the deck.
#[must_use]
pub const fn is_movable(node: usize) -> bool {
    node < NODES && row_of(node) > 0
}

/// Returns `true` if joint `node` carries a load or rests on a support.
///
/// A structure has to reach all of these joints; see
/// [`defects`](crate::connectivity::defects).
#[must_use]
pub const fn is_anchor(node: usize) -> bool {
    node < COLUMNS
}

/// The joint with the pinned support: it can move neither horizontally nor vertically.
pub const PIN: usize = node(0, 0);

/// The joint with the roller support: it can move horizontally only.
pub const ROLLER: usize = node(COLUMNS - 1, 0);

/// The two joints of every candidate member, lower index first.
///
/// Ordered by kind: horizontals row by row, then verticals, then for every panel the
/// rising and the falling diagonal.
pub const MEMBER_NODES: [[usize; 2]; MEMBERS] = member_nodes();

/// For every degree of freedom, whether a support holds it.
///
/// Degrees of freedom are numbered `2 * node` (horizontal) and `2 * node + 1` (vertical).
pub const SUPPORTED: [bool; DOFS] = supported();

/// The load vector in newtons, indexed like [`SUPPORTED`].
pub const LOADS: [f64; DOFS] = loads();

/// Enumerates the candidate members of the grid.
const fn member_nodes() -> [[usize; 2]; MEMBERS] {
    let mut members = [[0; 2]; MEMBERS];
    let mut count = 0;
    let mut row = 0;

    while row < ROWS {
        let mut column = 0;

        while column + 1 < COLUMNS {
            members[count] = [node(column, row), node(column + 1, row)];
            count += 1;
            column += 1;
        }

        row += 1;
    }

    row = 0;

    while row + 1 < ROWS {
        let mut column = 0;

        while column < COLUMNS {
            members[count] = [node(column, row), node(column, row + 1)];
            count += 1;
            column += 1;
        }

        row += 1;
    }

    row = 0;

    while row + 1 < ROWS {
        let mut column = 0;

        while column + 1 < COLUMNS {
            members[count] = [node(column, row), node(column + 1, row + 1)];
            members[count + 1] = [node(column + 1, row), node(column, row + 1)];
            count += 2;
            column += 1;
        }

        row += 1;
    }

    assert!(count == MEMBERS, "every candidate member is enumerated");

    members
}

/// Marks both directions of the pin and the vertical direction of the roller.
const fn supported() -> [bool; DOFS] {
    let mut mask = [false; DOFS];

    mask[2 * PIN] = true;
    mask[2 * PIN + 1] = true;
    mask[2 * ROLLER + 1] = true;

    mask
}

/// Puts [`DECK_LOAD`] on every deck joint between the supports, pointing down.
const fn loads() -> [f64; DOFS] {
    let mut loads = [0.0; DOFS];
    let mut column = 1;

    while column + 1 < COLUMNS {
        loads[2 * node(column, 0) + 1] = -DECK_LOAD;
        column += 1;
    }

    loads
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every candidate member joins two different, neighboring joints, and none is listed twice.
    #[test]
    fn members_are_distinct_neighbors() {
        for (index, &[a, b]) in MEMBER_NODES.iter().enumerate() {
            assert!(a < b && b < NODES);
            assert!(column_of(a).abs_diff(column_of(b)) <= 1);
            assert!(row_of(a).abs_diff(row_of(b)) <= 1);
            assert!(!MEMBER_NODES[..index].contains(&[a, b]));
        }
    }

    /// The derived counts agree with the grid they are derived from.
    #[test]
    fn counts_match_the_grid() {
        assert_eq!(MEMBERS, 56);
        assert_eq!((0..NODES).filter(|&node| is_movable(node)).count(), MOVABLE);
        assert_eq!(SUPPORTED.iter().filter(|&&held| held).count(), 3);
    }

    /// The five deck loads add up and spare the supported joints.
    #[test]
    fn loads_sit_on_the_interior_deck() {
        let total: f64 = LOADS.iter().sum();

        assert!((total + 5.0 * DECK_LOAD).abs() < 1e-9);
        assert!(LOADS[2 * PIN + 1].abs() < 1e-9 && LOADS[2 * ROLLER + 1].abs() < 1e-9);
    }
}
