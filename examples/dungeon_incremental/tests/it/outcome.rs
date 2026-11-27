//! What a run delivers: a valid layout within the budget, with no heap allocation.

use dungeon_incremental::{Dungeon, Settings, SplitMix64, anneal};

/// Seeds checked for a valid layout. A subset of the 300 seeds surveyed in the crate docs.
const SEEDS: core::ops::Range<u64> = 0..8;

/// Generates the dungeon for `seed` and returns it with the generator positioned after it.
fn generated(seed: u64) -> (SplitMix64, Dungeon) {
    let mut rng = SplitMix64::new(seed);
    let dungeon = Dungeon::generate(&mut rng);

    (rng, dungeon)
}

/// The default budget turns a random scatter into a buildable dungeon.
///
/// In debug builds this also runs the oracle comparison after every 1024 proposals of every
/// run, see `assert_bookkeeping`.
#[test]
fn default_budget_yields_valid_layouts() {
    for seed in SEEDS {
        let (mut rng, mut dungeon) = generated(seed);
        let outcome = anneal(&mut dungeon, &mut rng, &Settings::default()).unwrap();

        assert!(!outcome.initial.is_valid(), "seed {seed} starts solved");
        assert!(outcome.best.is_valid(), "seed {seed}: {:?}", outcome.best);
        assert!(outcome.best.total() < outcome.initial.total());
        assert_eq!(outcome.steps, Settings::default().steps);
        assert_eq!(dungeon.breakdown(), outcome.best);
    }
}

/// A delta evaluation visits a small fraction of the 564 terms of a full evaluation.
#[test]
fn delta_visits_few_energy_terms() {
    let (mut rng, mut dungeon) = generated(7);
    let outcome = anneal(&mut dungeon, &mut rng, &Settings::default()).unwrap();
    let terms_per_proposal = outcome.terms_visited / outcome.steps;

    assert!(terms_per_proposal < 564 / 5, "{terms_per_proposal} terms");
}

/// Annealing allocates nothing: not per proposal, not per new best, not at setup.
///
/// The library is `no_std` without `alloc`, so this cannot fail by construction. The test
/// measures it anyway, with a counting global allocator, to cover the kernel as well.
#[test]
fn annealing_does_not_allocate() {
    let (mut rng, mut dungeon) = generated(7);
    let settings = Settings {
        steps: 20_000,
        ..Settings::default()
    };

    let allocations = allocation_counter::measure(|| {
        anneal(&mut dungeon, &mut rng, &settings).unwrap();
    });

    assert_eq!(allocations.count_total, 0);
    assert_eq!(allocations.bytes_total, 0);
}
