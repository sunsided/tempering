//! Counting what is structurally wrong with a topology, without solving anything.

use crate::design::Design;
use crate::layout::{MEMBER_NODES, MEMBERS, NODES, PIN, is_anchor};

/// A disjoint-set forest over the joints, for finding connected parts of the structure.
struct Components {
    /// Parent of every joint in its tree; a root is its own parent.
    parent: [usize; NODES],
}

impl Components {
    /// Creates the forest in which every joint is alone.
    fn new() -> Self {
        Self {
            parent: core::array::from_fn(|node| node),
        }
    }

    /// Returns the representative of the part that contains `node`, halving paths on the
    /// way.
    fn find(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            self.parent[node] = self.parent[self.parent[node]];
            node = self.parent[node];
        }

        node
    }

    /// Joins the parts of `a` and `b`.
    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.parent[a.max(b)] = a.min(b);
    }
}

/// Returns the number of connectivity defects of `design`.
///
/// The *main part* is everything connected to the pinned support through present members.
/// A defect is a joint outside the main part that should be in it: a loaded joint, a
/// support, or any joint with a member attached.
///
/// Zero means one connected structure that reaches every load and both supports. It does
/// not mean the structure is rigid; that is what the stiffness solve finds out. Members
/// that are attached but carry nothing are not counted either: they cost mass and buy no
/// stiffness, so the other terms of the objective remove them.
#[must_use]
pub fn defects(design: &Design) -> u32 {
    let mut components = Components::new();
    let mut attached = [false; NODES];

    for member in (0..MEMBERS).filter(|&member| design.section(member).is_present()) {
        let [a, b] = MEMBER_NODES[member];

        components.union(a, b);
        attached[a] = true;
        attached[b] = true;
    }

    let main = components.find(PIN);
    let mut defects = 0;

    for (node, &attached) in attached.iter().enumerate() {
        let needed = is_anchor(node) || attached;

        defects += u32::from(needed && components.find(node) != main);
    }

    defects
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Section;
    use crate::layout::{COLUMNS, node};

    /// Returns the index of the member between joints `a` and `b`.
    fn member(a: usize, b: usize) -> usize {
        MEMBER_NODES
            .iter()
            .position(|&ends| ends == [a.min(b), a.max(b)])
            .unwrap()
    }

    /// Builds a design with only the deck members present.
    fn deck_only() -> Design {
        (0..COLUMNS - 1).fold(Design::uniform(Section::ABSENT), |design, column| {
            design.with_section(
                member(node(column, 0), node(column + 1, 0)),
                Section::HEAVIEST,
            )
        })
    }

    /// The full ground structure is one connected piece.
    #[test]
    fn ground_structure_has_no_defects() {
        assert_eq!(defects(&Design::ground_structure()), 0);
    }

    /// Without members, every anchor but the pin is detached.
    #[test]
    fn empty_design_misses_every_other_anchor() {
        // The pin is trivially connected to itself; the other six deck joints are not.
        assert_eq!(defects(&Design::uniform(Section::ABSENT)), 6);
    }

    /// The deck chord alone connects all anchors.
    #[test]
    fn deck_alone_is_connected() {
        assert_eq!(defects(&deck_only()), 0);
    }

    /// A member hanging off the structure is not a connectivity defect.
    #[test]
    fn loose_end_is_tolerated() {
        let design = deck_only().with_section(member(node(2, 0), node(2, 1)), Section::HEAVIEST);

        assert_eq!(defects(&design), 0);
    }

    /// A member without a path to the pin detaches both of its joints.
    #[test]
    fn floating_member_detaches_two_joints() {
        let design = deck_only().with_section(member(node(2, 2), node(3, 2)), Section::HEAVIEST);

        assert_eq!(defects(&design), 2);
    }

    /// Cutting the deck detaches the three deck joints beyond the cut.
    #[test]
    fn gap_in_the_deck_detaches_the_far_side() {
        let design = deck_only().with_section(member(node(3, 0), node(4, 0)), Section::ABSENT);

        assert_eq!(defects(&design), 3);
    }
}
