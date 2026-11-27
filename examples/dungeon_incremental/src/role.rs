//! Room roles and how much they like to be next to each other.

/// What a room is used for.
///
/// Roles are what the *swap* move exchanges between two rooms. They drive the thematic
/// adjacency term of the energy, and the [`Entrance`](Role::Entrance) is where reachability
/// is measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// Where the party enters. Exactly one room has this role.
    Entrance,
    /// The final encounter. Wants to be far from the entrance and next to the treasury.
    Boss,
    /// Loot. Belongs next to the boss, not next to the entrance or the cells.
    Treasury,
    /// A quiet place that pairs with libraries and dislikes barracks.
    Shrine,
    /// Pairs with shrines and other libraries.
    Library,
    /// Pairs with barracks and the treasury.
    Armory,
    /// Guard quarters. Cluster with each other, with armories and near the entrance.
    Barracks,
    /// Filler rooms that cluster among themselves.
    Cell,
}

impl Role {
    /// Number of distinct roles.
    pub const COUNT: usize = 8;

    /// Returns the row and column of this role in [`AFFINITY`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the letter that stands for this role in a rendered map.
    #[must_use]
    pub const fn glyph(self) -> char {
        match self {
            Self::Entrance => 'E',
            Self::Boss => 'B',
            Self::Treasury => 'T',
            Self::Shrine => 'S',
            Self::Library => 'L',
            Self::Armory => 'A',
            Self::Barracks => 'K',
            Self::Cell => 'c',
        }
    }

    /// Returns the thematic cost of having a room of this role close to one of role `other`.
    ///
    /// Negative values are pairs that belong together, positive values are pairs that should
    /// be kept apart. The relation is symmetric.
    #[must_use]
    pub const fn affinity(self, other: Self) -> i32 {
        AFFINITY[self.index()][other.index()]
    }
}

/// Thematic cost per close pair of rooms, indexed by [`Role::index`] of both rooms.
///
/// Symmetric. Rows and columns are in declaration order: entrance, boss, treasury, shrine,
/// library, armory, barracks, cell.
const AFFINITY: [[i32; Role::COUNT]; Role::COUNT] = [
    [0, 6, 4, 0, 0, -1, -2, 0],
    [6, 0, -4, 2, 0, 0, -1, 0],
    [4, -4, 0, 0, 0, -2, 0, 3],
    [0, 2, 0, -1, -3, 0, 2, 1],
    [0, 0, 0, -3, -1, 0, 2, 0],
    [-1, 0, -2, 0, 0, 0, -3, 0],
    [-2, -1, 0, 2, 2, -3, -1, 0],
    [0, 0, 3, 1, 0, 0, 0, -1],
];

#[cfg(test)]
mod tests {
    use super::{AFFINITY, Role};

    /// A swap of two roles must not change the cost of the pair itself, which needs symmetry.
    #[test]
    fn affinity_is_symmetric() {
        for (row, costs) in AFFINITY.iter().enumerate() {
            for (column, &cost) in costs.iter().enumerate() {
                assert_eq!(cost, AFFINITY[column][row], "({row}, {column})");
            }
        }
    }

    /// The table is addressed by discriminant, so the first and last role pin its layout.
    #[test]
    fn affinity_is_indexed_by_declaration_order() {
        assert_eq!(Role::Entrance.affinity(Role::Boss), 6);
        assert_eq!(Role::Cell.affinity(Role::Cell), -1);
        assert_eq!(Role::Armory.affinity(Role::Barracks), -3);
    }
}
