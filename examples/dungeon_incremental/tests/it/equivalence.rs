//! Incremental evaluation against the full-energy oracle.
//!
//! Every property walks a random dungeon through a random sequence of moves and compares
//! what the caches say with what a recomputation from the rooms says. All energies are
//! integers, so "equal" means equal.

use dungeon_incremental::{Dungeon, MAX_SHIFT, Move, ROOMS, RoomMoves, SplitMix64};
use proptest::prelude::{Just, Strategy, any, prop_assert, prop_assert_eq, prop_oneof, proptest};
use temper_sa::contract::{delta_residual, undo_restores};
use temper_sa::{Proposal, ReversibleProblem};

/// Largest number of moves in one random walk.
const MAX_WALK: usize = 96;

/// [`ROOMS`] in the type of the room indices inside a [`Move`].
const ROOM_IDS: u8 = 32;

const _: () = assert!(ROOM_IDS as usize == ROOMS);

/// A room index.
fn rooms() -> impl Strategy<Value = u8> {
    0..ROOM_IDS
}

/// Any move, including translations far larger than the proposal ever draws.
///
/// Full-range shifts throw rooms out of the grid and back, which exercises the clamped
/// border buckets and the boundary term.
fn moves() -> impl Strategy<Value = Move> {
    let near = -MAX_SHIFT..=MAX_SHIFT;

    prop_oneof![
        4 => (rooms(), near.clone(), near)
            .prop_map(|(room, dx, dy)| Move::Translate { room, dx, dy }),
        1 => (rooms(), any::<i8>(), any::<i8>())
            .prop_map(|(room, dx, dy)| Move::Translate { room, dx, dy }),
        1 => rooms().prop_map(|room| Move::Rotate { room }),
        2 => (rooms(), 1..ROOM_IDS)
            .prop_map(|(a, step)| Move::SwapRoles { a, b: (a + step) % ROOM_IDS }),
    ]
}

/// A sequence of moves to apply one after the other.
fn walks() -> impl Strategy<Value = Vec<Move>> {
    proptest::collection::vec(moves(), 1..MAX_WALK)
}

/// A freshly generated dungeon.
fn dungeons() -> impl Strategy<Value = Dungeon> {
    any::<u64>().prop_map(|seed| Dungeon::generate(&mut SplitMix64::new(seed)))
}

/// A dungeon that has drifted away from its generated layout by a walk of moves.
fn walked_dungeons() -> impl Strategy<Value = Dungeon> {
    (dungeons(), walks()).prop_flat_map(|(mut dungeon, walk)| {
        for mv in &walk {
            dungeon.apply(mv);
        }

        Just(dungeon)
    })
}

proptest! {
    /// The delta of every move equals the difference of two full evaluations.
    #[test]
    fn delta_equals_the_oracle_difference(mut dungeon in dungeons(), walk in walks()) {
        for mv in &walk {
            let before = dungeon.full_energy();
            let predicted = dungeon.delta_energy(mv);
            dungeon.apply(mv);
            let actual = f64::from(dungeon.full_energy() - before);

            prop_assert_eq!(predicted.to_bits(), actual.to_bits(), "{:?}: {}", mv, predicted);
        }
    }

    /// The contract check of the kernel agrees: the residual is exactly zero.
    #[test]
    fn contract_residual_is_zero(mut dungeon in walked_dungeons(), mv in moves()) {
        let residual = delta_residual(&mut dungeon, &mv);

        prop_assert_eq!(residual.to_bits(), 0.0_f64.to_bits());
    }

    /// After any walk, every cache equals its rebuild from the rooms.
    #[test]
    fn caches_survive_any_walk(mut dungeon in dungeons(), walk in walks()) {
        for mv in &walk {
            dungeon.apply(mv);

            prop_assert!(dungeon.caches_are_consistent(), "after {:?}", mv);
        }
    }

    /// Undo restores rooms and caches exactly, also when unwinding a whole walk.
    #[test]
    fn undo_is_exact(mut dungeon in walked_dungeons(), walk in walks()) {
        let original = dungeon;
        prop_assert!(undo_restores(&mut dungeon, &walk[0]));

        let mut tokens = Vec::with_capacity(walk.len());

        for mv in &walk {
            tokens.push(dungeon.apply(mv));
        }

        while let Some(token) = tokens.pop() {
            dungeon.undo(token);
        }

        prop_assert_eq!(dungeon, original);
    }

    /// Evaluating a delta or pricing a move does not change the dungeon.
    #[test]
    fn evaluation_is_pure(dungeon in walked_dungeons(), mv in moves()) {
        let untouched = dungeon;
        let _ = dungeon.delta_energy(&mv);
        let _ = dungeon.work_units(&mv);

        prop_assert_eq!(dungeon, untouched);
    }

    /// The proposal only draws moves the dungeon can take: valid rooms, distinct swap pairs.
    #[test]
    fn proposals_are_well_formed(dungeon in dungeons(), seed in any::<u64>()) {
        let mut rng = SplitMix64::new(seed);

        for _ in 0..256 {
            match RoomMoves.propose(&dungeon, &mut rng) {
                Move::Translate { room, dx, dy } => {
                    prop_assert!(usize::from(room) < ROOMS);
                    prop_assert!(dx.abs() <= MAX_SHIFT && dy.abs() <= MAX_SHIFT);
                }
                Move::Rotate { room } => prop_assert!(usize::from(room) < ROOMS),
                Move::SwapRoles { a, b } => {
                    prop_assert!(usize::from(a) < ROOMS && usize::from(b) < ROOMS);
                    prop_assert!(a != b);
                }
            }
        }
    }
}
