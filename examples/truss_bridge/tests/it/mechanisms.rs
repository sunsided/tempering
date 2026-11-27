//! Designs that cannot carry the load are priced, never crash, and never win.

use temper_san::TransactionalProblem;
use truss_bridge::layout::{COLUMNS, MEMBER_NODES, MEMBERS, node};
use truss_bridge::{Bridge, Design, Section, Weights};

/// Returns the index of the member between joints `a` and `b`.
fn member(a: usize, b: usize) -> usize {
    MEMBER_NODES
        .iter()
        .position(|&ends| ends == [a.min(b), a.max(b)])
        .unwrap()
}

/// Builds the design with only the deck members, in the heaviest profile: connected, but a
/// mechanism under vertical loads.
fn deck_only() -> Design {
    (0..COLUMNS - 1).fold(Design::uniform(Section::ABSENT), |design, column| {
        design.with_section(
            member(node(column, 0), node(column + 1, 0)),
            Section::HEAVIEST,
        )
    })
}

/// Returns the energy of `design` with the default weights.
fn energy(design: Design) -> f64 {
    match Bridge::new(design, Weights::default()) {
        Ok(bridge) => TransactionalProblem::energy(&bridge),
        Err(_) => f64::INFINITY,
    }
}

/// A deck without bracing is a mechanism, priced far above the ground structure.
#[test]
fn mechanism_costs_more_than_the_ground_structure() {
    let mechanism = energy(deck_only());
    let ground = energy(Design::ground_structure());

    assert!(!mechanism.is_nan());
    assert!(mechanism > 10.0 * ground, "{mechanism} against {ground}");
}

/// The empty design is priced by its connectivity defects.
#[test]
fn empty_design_is_disconnected_and_expensive() {
    let empty = energy(Design::uniform(Section::ABSENT));

    assert!(!empty.is_nan());
    assert!(empty > 30_000.0, "{empty}");
}

/// Removing any one member gives a finite or infinite energy, never NaN.
#[test]
fn removing_any_single_member_never_produces_nan() {
    let ground = Design::ground_structure();

    for index in 0..MEMBERS {
        let value = energy(ground.with_section(index, Section::ABSENT));

        assert!(!value.is_nan(), "member {index}");
    }
}
