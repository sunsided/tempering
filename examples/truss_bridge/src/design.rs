//! The design variables of the bridge and the moves that change them.

use femto::Scalar;

use crate::catalog::Section;
use crate::layout::{
    MAX_OFFSET, MEMBER_NODES, MEMBERS, NODE_STEP, NODES, SPACING, column_of, is_movable, row_of,
};

/// Everything the annealer decides: a [`Section`] per candidate member and an offset per
/// joint.
///
/// A design is plain data of fixed size, about 100 bytes. It is the
/// [`Snapshot`](temper_san::Snapshot) of the [`Bridge`](crate::Bridge), so keeping the best
/// design costs one copy.
///
/// All values are discrete. That makes applying a move and applying its inverse restore a
/// design bit for bit, with no rounding to think about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Design {
    /// What every candidate member is made of, indexed like
    /// [`MEMBER_NODES`].
    sections: [Section; MEMBERS],
    /// Offset of every joint from its grid position, in steps of
    /// [`NODE_STEP`] along x and y. Each component lies in
    /// `-MAX_OFFSET..=MAX_OFFSET`, and is zero for joints that are not movable.
    offsets: [[i8; 2]; NODES],
}

impl Design {
    /// Creates the design with every candidate member made of `section` and every joint on
    /// the grid.
    #[must_use]
    pub const fn uniform(section: Section) -> Self {
        Self {
            sections: [section; MEMBERS],
            offsets: [[0; 2]; NODES],
        }
    }

    /// Creates the design every run of the example starts from: the full ground structure
    /// in the heaviest profile.
    ///
    /// It is stiff and safe, and far heavier than it needs to be.
    #[must_use]
    pub const fn ground_structure() -> Self {
        Self::uniform(Section::HEAVIEST)
    }

    /// Returns what member `member` is made of.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub const fn section(&self, member: usize) -> Section {
        self.sections[member]
    }

    /// Returns the offset of joint `node` from its grid position, in steps.
    ///
    /// # Panics
    ///
    /// Panics if `node` is not below [`NODES`].
    #[must_use]
    pub const fn offset(&self, node: usize) -> [i8; 2] {
        self.offsets[node]
    }

    /// Returns the position of joint `node` in meters, x along the span and y upwards.
    ///
    /// # Panics
    ///
    /// Panics if `node` is not below [`NODES`].
    #[must_use]
    pub fn position(&self, node: usize) -> [f64; 2] {
        let [dx, dy] = self.offsets[node];
        let [x, y] = grid_position(node);

        [x + f64::from(dx) * NODE_STEP, y + f64::from(dy) * NODE_STEP]
    }

    /// Returns the position of every joint in meters, indexed like the joints.
    #[must_use]
    pub fn positions(&self) -> [[f64; 2]; NODES] {
        core::array::from_fn(|node| self.position(node))
    }

    /// Returns the vector from the first to the second joint of member `member`, in meters.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub fn span(&self, member: usize) -> [f64; 2] {
        let [a, b] = MEMBER_NODES[member];
        let [from, to] = [self.position(a), self.position(b)];

        [to[0] - from[0], to[1] - from[1]]
    }

    /// Returns the length of member `member` in meters. Never below 0.5 m.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub fn length(&self, member: usize) -> f64 {
        let [dx, dy] = self.span(member);

        Scalar::sqrt(dx * dx + dy * dy)
    }

    /// Returns the mass of all present members in kilograms.
    #[must_use]
    pub fn mass(&self) -> f64 {
        (0..MEMBERS)
            .filter_map(|member| {
                let profile = self.sections[member].profile()?;

                Some(profile.linear_density() * self.length(member))
            })
            .sum()
    }

    /// Returns the number of present members.
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.sections
            .iter()
            .filter(|section| section.is_present())
            .count()
    }

    /// Returns this design with member `member` made of `section`, for building designs by
    /// hand.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub const fn with_section(mut self, member: usize, section: Section) -> Self {
        self.sections[member] = section;
        self
    }

    /// Makes `mv` and returns the move that takes it back.
    ///
    /// Applying the returned move restores the design exactly. A move that changes nothing
    /// is its own inverse.
    pub const fn apply(&mut self, mv: &Move) -> Move {
        match *mv {
            Move::Resection { member, section } => {
                let previous = self.sections[member];
                self.sections[member] = section;

                Move::Resection {
                    member,
                    section: previous,
                }
            }
            Move::Shift { node, offset } => {
                let previous = self.offsets[node];
                self.offsets[node] = offset;

                Move::Shift {
                    node,
                    offset: previous,
                }
            }
        }
    }
}

/// Returns the grid position of joint `node` in meters: where it sits with a zero offset.
///
/// # Panics
///
/// Panics if `node` is not below [`NODES`].
#[must_use]
pub fn grid_position(node: usize) -> [f64; 2] {
    assert!(node < NODES, "joint {node} is not part of the layout");

    [
        grid_coordinate(column_of(node)),
        grid_coordinate(row_of(node)),
    ]
}

/// Returns the grid coordinate of column or row `index` in meters.
fn grid_coordinate(index: usize) -> f64 {
    let index = u8::try_from(index).expect("the grid has far fewer than 256 rows and columns");

    f64::from(index) * SPACING
}

/// One local change of a [`Design`].
///
/// The variants are only built by [`Move::resection`] and [`Move::shift`], which check the
/// indices and ranges. A `Move` that exists is therefore valid for every design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Move {
    /// Makes one member of another [`Section`]: adds it, removes it, or changes its
    /// material or cross-section class.
    Resection {
        /// The member to change. Below [`MEMBERS`].
        member: usize,
        /// What the member is made of afterwards.
        section: Section,
    },
    /// Puts one movable joint at another offset from its grid position.
    Shift {
        /// The joint to move. Movable, see [`is_movable`].
        node: usize,
        /// The offset afterwards, in steps. Each component in `-MAX_OFFSET..=MAX_OFFSET`.
        offset: [i8; 2],
    },
}

impl Move {
    /// Creates the move that makes `member` of `section`.
    ///
    /// Returns `None` if `member` is not below [`MEMBERS`].
    #[must_use]
    pub const fn resection(member: usize, section: Section) -> Option<Self> {
        if member < MEMBERS {
            Some(Self::Resection { member, section })
        } else {
            None
        }
    }

    /// Creates the move that puts joint `node` at `offset` steps from its grid position.
    ///
    /// Returns `None` if the joint is not movable or a component of the offset is outside
    /// `-MAX_OFFSET..=MAX_OFFSET`.
    #[must_use]
    pub const fn shift(node: usize, offset: [i8; 2]) -> Option<Self> {
        let in_range = offset[0].abs() <= MAX_OFFSET && offset[1].abs() <= MAX_OFFSET;

        if is_movable(node) && in_range {
            Some(Self::Shift { node, offset })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::node;

    /// The ground structure has every member and every joint on the grid.
    #[test]
    fn joints_start_on_the_grid() {
        let design = Design::ground_structure();

        assert_eq!(design.position(node(3, 2)), [6.0, 4.0]);
        assert_eq!(design.member_count(), MEMBERS);
    }

    /// Applying a move and then the move it returned restores the design.
    #[test]
    fn apply_returns_the_inverse() {
        let original = Design::ground_structure();
        let mut design = original;

        let shift = Move::shift(node(2, 1), [3, -2]).unwrap();
        let back = design.apply(&shift);
        assert_eq!(design.position(node(2, 1)), [4.75, 1.5]);
        design.apply(&back);

        let removal = Move::resection(5, Section::ABSENT).unwrap();
        let back = design.apply(&removal);
        assert_eq!(design.member_count(), MEMBERS - 1);
        design.apply(&back);

        assert_eq!(design, original);
    }

    /// The constructors refuse out-of-range members, fixed joints and offsets.
    #[test]
    fn invalid_moves_cannot_be_built() {
        assert_eq!(Move::resection(MEMBERS, Section::ABSENT), None);
        assert_eq!(Move::shift(node(2, 0), [1, 0]), None);
        assert_eq!(Move::shift(node(2, 1), [MAX_OFFSET + 1, 0]), None);
        assert_eq!(Move::shift(NODES, [0, 0]), None);
    }

    /// The mass is the sum of length times linear density of present members.
    #[test]
    fn mass_adds_up_member_by_member() {
        let empty = Design::uniform(Section::ABSENT);
        let one = empty.with_section(0, Section::HEAVIEST);

        assert!(empty.mass().abs() < 1e-12);
        // 2 m of 40 cm² steel at 7850 kg/m³.
        assert!((one.mass() - 62.8).abs() < 1e-9);
    }
}
