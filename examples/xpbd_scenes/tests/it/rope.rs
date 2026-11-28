//! The rope keeps its length and does not gain energy.

use xpbd_scenes::Rope;

/// A rope of rigid links stays within half a percent of its length and loses, never
/// gains, energy.
#[test]
fn rope_is_inextensible_and_dissipative() {
    let mut rope = Rope::new(20, 1.0, 0.2);

    let summary = rope.simulate(60, 40).unwrap();

    assert!(summary.max_stretch < 5e-3, "{summary:?}");
    assert!(
        summary.final_energy <= summary.initial_energy,
        "{summary:?}"
    );
    assert!(rope.body.lowest() < -0.1, "{summary:?}");
}

/// Two identical runs agree bit for bit.
#[test]
fn rope_is_deterministic() {
    let run = || {
        let mut rope = Rope::new(10, 1.0, 0.2);
        rope.simulate(30, 10).unwrap();
        rope.body
    };

    assert_eq!(run(), run());
}
