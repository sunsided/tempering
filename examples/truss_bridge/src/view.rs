//! What a renderer needs to draw a design: its members with positions and stresses.

use crate::analysis::Response;
use crate::catalog::Profile;
use crate::design::Design;
use crate::layout::{MEMBER_NODES, MEMBERS, NODES};

/// One present member, ready to draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Member {
    /// Index of the member among the candidates of the layout.
    pub index: usize,
    /// The two joints the member connects.
    pub ends: [usize; 2],
    /// Position of the first joint in meters, without displacement.
    pub from: [f64; 2],
    /// Position of the second joint in meters, without displacement.
    pub to: [f64; 2],
    /// What the member is made of.
    pub profile: &'static Profile,
    /// Axial stress in pascals, positive in tension.
    pub stress: f64,
}

impl Member {
    /// Returns the stress as a fraction of the allowable stress. Above one means overstressed.
    #[must_use]
    pub const fn utilization(&self) -> f64 {
        self.stress.abs() / self.profile.allowable_stress
    }

    /// Returns `true` if the member is pulled, `false` if it is pushed or idle.
    #[must_use]
    pub const fn is_in_tension(&self) -> bool {
        self.stress > 0.0
    }

    /// Returns both end positions displaced by `scale` times the joint displacements of
    /// `response`, for drawing an exaggerated deformed shape.
    #[must_use]
    pub fn displaced(&self, response: &Response, scale: f64) -> [[f64; 2]; 2] {
        let moved = |position: [f64; 2], node: usize| {
            let [ux, uy] = response.displacement_of(node);

            [position[0] + scale * ux, position[1] + scale * uy]
        };

        [moved(self.from, self.ends[0]), moved(self.to, self.ends[1])]
    }
}

/// Iterates over the present members of `design` with their stresses from `response`.
///
/// Pass the design and response of a [`Bridge`](crate::Bridge), or any design with the
/// response a [`Solver`](crate::analysis::Solver) computed for it.
pub fn members<'a>(
    design: &'a Design,
    response: &'a Response,
) -> impl Iterator<Item = Member> + 'a {
    members_at(design, design.positions(), response)
}

/// Iterates over the present members of `design` with their joints at `positions`, for a
/// design whose joints a [refinement](crate::refine) has moved off the step grid.
pub fn members_at<'a>(
    design: &'a Design,
    positions: [[f64; 2]; NODES],
    response: &'a Response,
) -> impl Iterator<Item = Member> + 'a {
    (0..MEMBERS).filter_map(move |index| {
        let profile = design.section(index).profile()?;
        let ends = MEMBER_NODES[index];

        Some(Member {
            index,
            ends,
            from: positions[ends[0]],
            to: positions[ends[1]],
            profile,
            stress: response.stress[index],
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::Bridge;
    use crate::objective::Weights;

    /// The view lists each present member once, with a plausible stress and deformed shape.
    #[test]
    fn every_present_member_is_listed_once() {
        let bridge = Bridge::new(Design::ground_structure(), Weights::default()).unwrap();
        let listed = members(bridge.design(), bridge.response());

        assert_eq!(listed.count(), MEMBERS);

        let deck = members(bridge.design(), bridge.response())
            .find(|member| member.index == 2)
            .unwrap();
        let [from, to] = deck.displaced(bridge.response(), 100.0);

        assert!(deck.is_in_tension() && deck.utilization() < 1.0);
        assert!(from[1] < deck.from[1] && to[1] < deck.to[1]);
    }
}
