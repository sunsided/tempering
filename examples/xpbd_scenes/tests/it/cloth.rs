//! The cloth hangs from its pins and respects frame budgets.

use xpbd_scenes::Cloth;
use xpbd_scenes::cloth::Compliances;

/// A small cloth, quick enough for debug builds.
fn cloth() -> Cloth {
    Cloth::new(10, 1.0, 0.2, 1.5, Compliances::default())
}

/// The pinned corners do not move, the cloth hangs down and settles, nothing is NaN.
#[test]
fn cloth_hangs_from_its_pins() {
    let mut cloth = cloth();
    let pins = [cloth.body.positions[0], cloth.body.positions[9]];

    let summary = cloth.simulate(180, 10, None).unwrap();

    assert_eq!([cloth.body.positions[0], cloth.body.positions[9]], pins);
    assert!(summary.lowest < 0.6 && summary.lowest > 0.4, "{summary:?}");
    assert!(summary.max_stretch < 0.06, "{summary:?}");
    assert!(summary.top_speed < 0.5, "{summary:?}");
    assert!(cloth.body.positions.iter().flatten().all(|c| c.is_finite()));
}

/// Under a budget of 60 % of a full frame, every frame stays within it by taking fewer
/// substeps, and the cloth still hangs.
#[test]
fn budget_caps_the_work_per_frame() {
    let mut full = cloth();
    let unlimited = full.simulate(60, 10, None).unwrap();
    let budget = unlimited.frames.max_work * 6 / 10;

    let mut capped = cloth();
    let summary = capped.simulate(60, 10, Some(budget)).unwrap();

    assert!(summary.frames.max_work <= budget);
    assert_eq!(summary.frames.max_substeps, 6);
    assert!(
        summary.lowest < 1.0 && summary.max_stretch < 0.15,
        "{summary:?}"
    );
}

/// A cloth dropped onto the ground (no pins hold it above) does not sink into it.
#[test]
fn ground_holds_the_cloth() {
    let mut cloth = Cloth::new(8, 2.0, 0.2, 0.3, Compliances::default());
    let summary = cloth.simulate(120, 10, None).unwrap();

    assert!(summary.lowest >= -1e-9, "{summary:?}");
}
