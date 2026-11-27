//! Reproducibility: the same seed gives the same moves, decisions and energies.

use dungeon_incremental::{
    Dungeon, DungeonAnnealer, RoomMoves, Settings, SplitMix64, anneal, assert_bookkeeping,
    new_annealer,
};
use temper_san::{Budget, StopReason, Symmetric};

/// Seed of the golden run.
const GOLDEN_SEED: u64 = 7;

/// Number of single steps the golden trace covers.
const TRACE_STEPS: u64 = 4096;

/// Offset basis of the 64-bit FNV-1a hash.
const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;

/// Prime of the 64-bit FNV-1a hash.
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Folds one 64-bit word into an FNV-1a hash, byte by byte.
fn fnv1a(hash: u64, word: u64) -> u64 {
    word.to_le_bytes().iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// The start of every run in this module: generator, dungeon and annealer for `seed`.
fn setup(seed: u64) -> (SplitMix64, Dungeon, DungeonAnnealer) {
    let mut rng = SplitMix64::new(seed);
    let dungeon = Dungeon::generate(&mut rng);
    let annealer = new_annealer(&dungeon, &Settings::default()).unwrap();

    (rng, dungeon, annealer)
}

/// Steps the golden configuration [`TRACE_STEPS`] times and hashes every step report:
/// delta, decision and resulting energy.
fn golden_trace() -> (u64, Dungeon, DungeonAnnealer) {
    let (mut rng, mut dungeon, mut annealer) = setup(GOLDEN_SEED);
    let mut proposal = Symmetric(RoomMoves);
    let mut hash = FNV_OFFSET;

    for _ in 0..TRACE_STEPS {
        let report = annealer
            .step(&mut dungeon, &mut proposal, &mut rng)
            .unwrap();

        hash = fnv1a(hash, report.delta.to_bits());
        hash = fnv1a(hash, u64::from(report.accepted));
        hash = fnv1a(hash, report.energy.to_bits());
    }

    (hash, dungeon, annealer)
}

/// Advances a fresh golden run to `steps` proposals in slices of the given budgets, cycling
/// through them.
fn sliced_run(steps: u64, budgets: &[Budget]) -> (Dungeon, DungeonAnnealer) {
    let (mut rng, mut dungeon, annealer) = setup(GOLDEN_SEED);
    let mut annealer = annealer.with_step_limit(steps);
    let mut proposal = Symmetric(RoomMoves);

    for budget in budgets.iter().cycle() {
        let mut slice = *budget;
        let progress = annealer
            .advance(&mut dungeon, &mut proposal, &mut rng, &mut slice)
            .unwrap();

        if progress.stop == StopReason::Completed {
            break;
        }
    }

    (dungeon, annealer)
}

/// A fixed seed reproduces the recorded sequence of deltas, decisions and energies.
///
/// If this fails after an intentional change to the proposal, the energy or the generator,
/// record the new values and call the change out as trace-breaking.
#[test]
fn fixed_seed_reproduces_the_golden_trace() {
    let (hash, dungeon, annealer) = golden_trace();
    let state = annealer.state();

    assert_eq!(hash, GOLDEN_TRACE_HASH, "hash {hash:#018x}");
    assert_eq!(
        state.energy.to_bits(),
        GOLDEN_ENERGY.to_bits(),
        "{}",
        state.energy
    );
    assert_eq!(state.stats.accepted, GOLDEN_ACCEPTED);
    assert_eq!(state.stats.uphill, GOLDEN_UPHILL);
    assert_bookkeeping(&annealer, &dungeon);
}

/// FNV-1a hash over delta, decision and energy of the first [`TRACE_STEPS`] steps.
const GOLDEN_TRACE_HASH: u64 = 0xD766_BAC7_EBCD_A4B2;

/// Current energy after the golden trace.
const GOLDEN_ENERGY: f64 = 2064.0;

/// Accepted proposals in the golden trace.
const GOLDEN_ACCEPTED: u64 = 1784;

/// Accepted uphill proposals in the golden trace.
const GOLDEN_UPHILL: u64 = 716;

/// Two runs from the same seed are indistinguishable, caches included.
#[test]
fn same_seed_gives_the_same_run() {
    let (first_hash, first_dungeon, first) = golden_trace();
    let (second_hash, second_dungeon, second) = golden_trace();

    assert_eq!(first_hash, second_hash);
    assert_eq!(first_dungeon, second_dungeon);
    assert_eq!(first.state(), second.state());
    assert_eq!(first.best_snapshot(), second.best_snapshot());
}

/// A different seed takes a different path; the trace is not a constant.
#[test]
fn different_seeds_give_different_runs() {
    let (_, golden, _) = golden_trace();
    let (mut rng, mut other, mut annealer) = setup(GOLDEN_SEED + 1);
    let mut proposal = Symmetric(RoomMoves);

    for _ in 0..TRACE_STEPS {
        annealer.step(&mut other, &mut proposal, &mut rng).unwrap();
    }

    assert_ne!(golden.rooms(), other.rooms());
}

/// Slicing the run by steps, by evaluations or by energy terms does not change its path.
///
/// The work-unit budget is the frame-budget case: 150 energy terms per slice, whatever
/// number of proposals that turns out to be.
#[test]
fn budget_slicing_does_not_change_the_run() {
    let (_, single_dungeon, single) = golden_trace();
    let budgets = [
        vec![Budget::Steps(1)],
        vec![Budget::Steps(1000), Budget::Evaluations(7)],
        vec![Budget::WorkUnits(150)],
        vec![
            Budget::WorkUnits(5000),
            Budget::Steps(3),
            Budget::WorkUnits(64),
        ],
    ];

    for slices in &budgets {
        let (dungeon, annealer) = sliced_run(TRACE_STEPS, slices);

        assert_eq!(dungeon, single_dungeon, "{slices:?}");
        assert_eq!(annealer.state(), single.state(), "{slices:?}");
    }
}

/// The full default run from the golden seed ends in the recorded layout energy.
#[test]
fn golden_seed_reproduces_the_final_layout() {
    let mut rng = SplitMix64::new(GOLDEN_SEED);
    let mut dungeon = Dungeon::generate(&mut rng);
    let outcome = anneal(&mut dungeon, &mut rng, &Settings::default()).unwrap();

    assert_eq!(outcome.best.total(), GOLDEN_BEST_ENERGY);
    assert_eq!(outcome.best_step, GOLDEN_BEST_STEP);
    assert_eq!(outcome.stats.accepted, GOLDEN_RUN_ACCEPTED);
    assert_eq!(dungeon.full_energy(), GOLDEN_BEST_ENERGY);
}

/// Energy of the best layout of the default run from the golden seed.
const GOLDEN_BEST_ENERGY: i32 = -132;

/// Step right after which the default run from the golden seed found its best layout.
const GOLDEN_BEST_STEP: u64 = 168_313;

/// Accepted proposals over the default run from the golden seed.
const GOLDEN_RUN_ACCEPTED: u64 = 23_271;
