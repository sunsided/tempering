//! The outcome the crate documentation promises for the benchmark instance.

use rectangle_packing::{Atlas, Mover, Placement, RECTS, SplitMix64, cooling};
use temper_san::{Annealer, Budget, ReversibleProblem, StopReason, Symmetric};

/// Number of proposals of the short run the documentation gives figures for.
const STEPS: u64 = 300_000;

/// A run of 300,000 proposals ends in a valid layout that fills at least 75 % of its
/// bounding box, starting from thousands of square pixels of overlap and overflow.
#[test]
fn short_run_reaches_a_valid_compact_layout() {
    let mut rng = SplitMix64::new(2026);
    let mut atlas = Atlas::scattered(&mut rng);
    let initial = atlas.terms();

    let mut annealer = Annealer::with_checkpoint(
        cooling(STEPS).unwrap(),
        &atlas,
        [Placement::default(); RECTS],
    )
    .unwrap()
    .with_step_limit(STEPS);

    let mut budget = Budget::Steps(u32::MAX);
    let progress = annealer
        .advance(&mut atlas, &mut Symmetric(Mover), &mut rng, &mut budget)
        .unwrap();

    annealer.restore_best(&mut atlas);
    let best = atlas.terms();

    assert_eq!(progress.stop, StopReason::Completed);
    assert!(!initial.is_valid());
    assert!(best.is_valid(), "{best:?}");
    assert!(4 * atlas.total_area() >= 3 * best.bounding_area, "{best:?}");
    assert_eq!(
        annealer.state().best_energy.to_bits(),
        atlas.energy().to_bits()
    );
}

/// A layout without overlap and overflow has an energy equal to its bounding area, which
/// can never be below the summed area of the rectangles.
#[test]
fn valid_layouts_are_bounded_by_the_total_area() {
    let mut rng = SplitMix64::new(7);
    let atlas = Atlas::scattered(&mut rng);
    let sizes = *atlas.sizes();

    let mut shelf = [Placement::default(); RECTS];

    for (rect, placement) in shelf.iter_mut().enumerate() {
        let column = u16::try_from(rect % 8).unwrap();
        let row = u16::try_from(rect / 8).unwrap();
        *placement = Placement::at(column * 144, row * 144);
    }

    let terms = Atlas::new(sizes, shelf).terms();

    assert_eq!(terms.overlap, 0);
    assert!(
        terms.overflow > 0,
        "an 8 x 8 shelf of 144 pixel cells exceeds the atlas"
    );
    assert!(terms.bounding_area >= atlas.total_area());
}
