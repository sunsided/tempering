//! Sequence moves: undo restores, and `path_delta` matches a full recomputation.

use proptest::prelude::*;
use temper_san::moves::{
    Closure, Relocate, Reverse, Rotate, SequenceMove, Swap, TourMove, path_delta,
};

/// An asymmetric link cost between two items, so that directions matter.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "`path_delta` hands items by reference"
)]
fn directed(a: &i64, b: &i64) -> i64 {
    (a - b) * (a - b) + 3 * a - b
}

/// A symmetric link cost between two items.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "`path_delta` hands items by reference"
)]
fn symmetric(a: &i64, b: &i64) -> i64 {
    (a - b).abs() * 7 + (a * b) % 5
}

/// Returns the sum of `cost` over all links of `items`.
fn total(items: &[i64], closure: Closure, cost: fn(&i64, &i64) -> i64) -> i64 {
    let open: i64 = items.windows(2).map(|pair| cost(&pair[0], &pair[1])).sum();

    match (closure, items) {
        (Closure::Closed, [first, .., last]) => open + cost(last, first),
        _ => open,
    }
}

/// Distinct items of a sequence between one and nine long.
fn items() -> impl Strategy<Value = Vec<i64>> {
    (1_usize..10).prop_flat_map(|len| {
        Just(
            (0..len)
                .map(|i| (i64::try_from(i).unwrap() * 37) % 11 - 5)
                .collect(),
        )
    })
}

/// A sequence together with one move of every kind that fits it.
fn sequence_and_move() -> impl Strategy<Value = (Vec<i64>, TourMove)> {
    items().prop_flat_map(|items| {
        let len = items.len();
        let swap = (0..len, 0..len).prop_map(|(a, b)| TourMove::from(Swap::new(a, b)));
        let relocate = (0..len, 0..len).prop_map(|(from, to)| Relocate { from, to }.into());
        let reverse = (0..len, 0..len).prop_map(|(a, b)| Reverse::new(a, b).into());
        let rotate = (0..=len, 0..=len).prop_flat_map(|(a, b)| {
            let (start, end) = (a.min(b), a.max(b));
            (0..=end - start).prop_map(move |by| Rotate { start, end, by }.into())
        });

        (Just(items), prop_oneof![swap, relocate, reverse, rotate])
    })
}

/// Returns `true` if the move's delta is exact for directed costs; reversals are not.
fn keeps_directions(mv: &TourMove) -> bool {
    !matches!(mv, TourMove::Reverse(_))
}

proptest! {
    /// Applying the inverse restores the sequence.
    #[test]
    fn inverse_restores((items, mv) in sequence_and_move()) {
        let mut changed = items.clone();
        mv.apply(&mut changed);
        mv.inverse().apply(&mut changed);

        prop_assert_eq!(changed, items);
    }

    /// The incremental cost change equals the difference of full costs, open and closed.
    #[test]
    fn delta_matches_recomputation((items, mv) in sequence_and_move()) {
        let mut after = items.clone();
        mv.apply(&mut after);

        for closure in [Closure::Open, Closure::Closed] {
            let expected = total(&after, closure, symmetric) - total(&items, closure, symmetric);
            prop_assert_eq!(path_delta(&mv, &items, closure, symmetric), expected, "{:?}", closure);

            if keeps_directions(&mv) {
                let expected = total(&after, closure, directed) - total(&items, closure, directed);
                prop_assert_eq!(path_delta(&mv, &items, closure, directed), expected, "{:?}", closure);
            }
        }
    }

    /// No move reports more than four broken or four created links.
    #[test]
    fn links_stay_small((items, mv) in sequence_and_move()) {
        for closure in [Closure::Open, Closure::Closed] {
            let links = mv.links(items.len(), closure);
            prop_assert!(links.removed().len() <= 4 && links.added().len() <= 4);
        }
    }
}

/// A relocation is a rotation of the range between both positions.
#[test]
fn relocation_moves_one_item() {
    let mut items = [0, 1, 2, 3, 4];

    Relocate { from: 1, to: 3 }.apply(&mut items);
    assert_eq!(items, [0, 2, 3, 1, 4]);

    Relocate { from: 4, to: 0 }.apply(&mut items);
    assert_eq!(items, [4, 0, 2, 3, 1]);
}

/// A rotation exchanges two adjacent segments.
#[test]
fn rotation_exchanges_segments() {
    let mut items = [0, 1, 2, 3, 4, 5];

    Rotate {
        start: 1,
        end: 5,
        by: 1,
    }
    .apply(&mut items);
    assert_eq!(items, [0, 2, 3, 4, 1, 5]);
}
