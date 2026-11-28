//! Membership moves keep the order of all other items and undo exactly.

use proptest::prelude::*;
use temper_san::moves::Membership;

proptest! {
    /// Insertions grow the prefix by one and their inverse restores everything.
    #[test]
    fn insertion_round_trips(len in 1_usize..9, active in 0_usize..9, picks in (0_usize..64, 0_usize..64)) {
        let active = active % len;
        let from = active + picks.0 % (len - active);
        let at = picks.1 % (active + 1);
        let items: Vec<usize> = (0..len).collect();

        let mut changed = items.clone();
        let mut count = active;
        let mv = Membership::Insert { from, at };
        mv.apply(&mut changed, &mut count);

        prop_assert_eq!(count, active + 1);
        prop_assert_eq!(changed[at], from);

        mv.inverse().apply(&mut changed, &mut count);
        prop_assert_eq!(count, active);
        prop_assert_eq!(changed, items);
    }
}

/// A removal returns an item to the pool behind the shrunk prefix.
#[test]
fn removal_returns_to_the_pool() {
    let mut items = [10, 11, 12, 13, 14];
    let mut active = 3;

    Membership::Remove { at: 0, to: 3 }.apply(&mut items, &mut active);

    assert_eq!(active, 2);
    assert_eq!(items, [11, 12, 13, 10, 14]);
}
