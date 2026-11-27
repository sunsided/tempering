//! Three ways to evaluate a proposal, and what they cost.
//!
//! 1. `copy_full`: copy the dungeon, apply the move to the copy, evaluate the copy from
//!    scratch. This is what an annealer with a `neighbor() -> State` interface does.
//! 2. `in_place_full`: apply the move in place, evaluate from scratch, undo.
//! 3. `in_place_delta`: ask the caches for the energy difference; nothing is mutated.
//!
//! All three return the same number for the same move, which the benchmark asserts before
//! it measures. The `evaluate` groups time a fixed batch of proposals against a fixed
//! layout, once for the scattered initial layout and once for a packed one late in a run.
//! The `anneal` group times complete annealing runs of all three strategies through the
//! kernel: [`CopyFull`] and the plain dungeon as evaluate-first problems, [`ApplyFull`] as an
//! apply-first problem.
//!
//! ```text
//! cargo bench -p dungeon-incremental
//! ```

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use dungeon_incremental::{Change, Dungeon, Move, RoomMoves, Settings, SplitMix64, anneal};
use rand_core::Rng;
use temper_san::{
    Annealer, Budget, Evaluation, Geometric, Proposal, ReversibleProblem, Symmetric,
    TransactionalProblem,
};

/// Seed of every layout and move batch in the benchmark.
const SEED: u64 = 7;

/// Number of proposals evaluated per iteration of the `evaluate` groups.
const BATCH: usize = 1024;

/// Number of proposals per iteration of the `anneal` group.
const ANNEAL_STEPS: u32 = 20_000;

/// A dungeon evaluated the classic way: every proposal copies the state and evaluates the
/// copy from scratch.
///
/// Implements the kernel's problem trait so that the same annealer can drive it. The energy
/// of the current state is remembered, as any implementation of this strategy would, and
/// kept current from the delta the annealer passes to `apply`.
struct CopyFull {
    /// The current layout.
    dungeon: Dungeon,
    /// Full energy of [`dungeon`](Self::dungeon).
    energy: f64,
}

impl CopyFull {
    /// Wraps `dungeon` and evaluates it once.
    fn new(dungeon: &Dungeon) -> Self {
        Self {
            dungeon: *dungeon,
            energy: f64::from(dungeon.full_energy()),
        }
    }
}

impl ReversibleProblem for CopyFull {
    type Move = Move;
    type Undo = (Change, f64);
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.energy
    }

    fn evaluate(&self, mv: &Move) -> Evaluation<f64> {
        Evaluation::new(f64::from(copy_full(&self.dungeon, *mv)) - self.energy)
    }

    fn apply(&mut self, mv: &Move, delta: f64) -> (Change, f64) {
        let undo = (self.dungeon.perform(mv), self.energy);
        self.energy += delta;

        undo
    }

    fn undo(&mut self, (change, energy): (Change, f64)) {
        self.dungeon.revert(change);
        self.energy = energy;
    }
}

/// A dungeon that makes every move in place, evaluates the result from scratch and reverts
/// it if the annealer rejects it.
///
/// This is the apply-first way through the kernel: there is no delta before the move.
struct ApplyFull {
    /// The current layout; holds the tried move while a trial is open.
    dungeon: Dungeon,
    /// Full energy of the layout as of the last committed move.
    energy: f64,
}

impl ApplyFull {
    /// Wraps `dungeon` and evaluates it once.
    fn new(dungeon: &Dungeon) -> Self {
        Self {
            dungeon: *dungeon,
            energy: f64::from(dungeon.full_energy()),
        }
    }
}

impl TransactionalProblem for ApplyFull {
    type Move = Move;
    type Trial = Change;
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.energy
    }

    fn begin(&mut self, mv: &Move) -> (Change, Evaluation<f64>) {
        let change = self.dungeon.perform(mv);
        let delta = f64::from(self.dungeon.full_energy()) - self.energy;

        (change, Evaluation::new(delta))
    }

    fn commit(&mut self, _mv: &Move, _trial: Change, delta: f64) {
        self.energy += delta;
    }

    fn rollback(&mut self, trial: Change) {
        self.dungeon.revert(trial);
    }
}

/// Draws moves for the wrapped dungeons exactly as [`RoomMoves`] draws them for the plain
/// one.
struct SameMoves;

impl Proposal<CopyFull> for SameMoves {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &CopyFull, rng: &mut R) -> Move {
        RoomMoves.propose(&problem.dungeon, rng)
    }
}

impl Proposal<ApplyFull> for SameMoves {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &ApplyFull, rng: &mut R) -> Move {
        RoomMoves.propose(&problem.dungeon, rng)
    }
}

/// Strategy 1: returns the full energy of a copy of `dungeon` with `mv` applied.
fn copy_full(dungeon: &Dungeon, mv: Move) -> i32 {
    let mut candidate = *dungeon;
    candidate.perform(&mv);

    candidate.full_energy()
}

/// Strategy 2: applies `mv` in place, evaluates from scratch and undoes the move.
fn in_place_full(dungeon: &mut Dungeon, mv: Move) -> i32 {
    let undo = dungeon.perform(&mv);
    let energy = dungeon.full_energy();
    dungeon.revert(undo);

    energy
}

/// Strategy 3: returns the full energy after `mv` as the known `current` energy plus the
/// incremental delta.
fn in_place_delta(dungeon: &Dungeon, current: f64, mv: Move) -> f64 {
    current + dungeon.evaluate(&mv).delta
}

/// Returns the scattered layout the golden seed generates.
fn scattered() -> Dungeon {
    Dungeon::generate(&mut SplitMix64::new(SEED))
}

/// Returns the packed, valid layout a default run from the golden seed ends in.
fn packed() -> Dungeon {
    let mut rng = SplitMix64::new(SEED);
    let mut dungeon = Dungeon::generate(&mut rng);
    anneal(&mut dungeon, &mut rng, &Settings::default()).expect("valid default settings");

    dungeon
}

/// Draws a batch of proposals for `dungeon`.
fn batch(dungeon: &Dungeon) -> Vec<Move> {
    let mut rng = SplitMix64::new(SEED ^ 0xBA7C);

    (0..BATCH)
        .map(|_| RoomMoves.propose(dungeon, &mut rng))
        .collect()
}

/// Checks that the three strategies agree on every move of the batch.
fn assert_strategies_agree(dungeon: &Dungeon, moves: &[Move]) {
    let current = ReversibleProblem::energy(dungeon);
    let mut scratch = *dungeon;

    for &mv in moves {
        let reference = copy_full(dungeon, mv);

        assert_eq!(in_place_full(&mut scratch, mv), reference);
        assert_eq!(
            in_place_delta(dungeon, current, mv).to_bits(),
            f64::from(reference).to_bits()
        );
    }
}

/// Times the three strategies on one batch of proposals against the layout `dungeon`.
fn bench_evaluate(criterion: &mut Criterion, layout: &str, dungeon: &Dungeon) {
    let moves = batch(dungeon);
    assert_strategies_agree(dungeon, &moves);

    let current = ReversibleProblem::energy(dungeon);
    let mut scratch = *dungeon;
    let mut group = criterion.benchmark_group("evaluate");
    group.throughput(Throughput::Elements(BATCH as u64));

    group.bench_function(BenchmarkId::new("copy_full", layout), |bencher| {
        bencher.iter(|| moves.iter().map(|&mv| copy_full(dungeon, mv)).sum::<i32>());
    });
    group.bench_function(BenchmarkId::new("in_place_full", layout), |bencher| {
        bencher.iter(|| {
            moves
                .iter()
                .map(|&mv| in_place_full(black_box(&mut scratch), mv))
                .sum::<i32>()
        });
    });
    group.bench_function(BenchmarkId::new("in_place_delta", layout), |bencher| {
        bencher.iter(|| {
            moves
                .iter()
                .map(|&mv| in_place_delta(black_box(dungeon), current, mv))
                .sum::<f64>()
        });
    });

    group.finish();
}

/// Times the evaluation strategies on the scattered and on the packed layout.
fn evaluate(criterion: &mut Criterion) {
    bench_evaluate(criterion, "scattered", &scattered());
    bench_evaluate(criterion, "packed", &packed());
}

/// Returns the cooling schedule of the `anneal` group: the default one, shortened.
fn schedule() -> Geometric<f64> {
    let settings = Settings::default();

    Geometric::new(settings.initial_temperature, settings.cooling).expect("valid settings")
}

/// Runs [`ANNEAL_STEPS`] proposals on `problem` and returns the energy the annealer tracks.
fn run<P, Q>(problem: &mut P, proposal: Q, rng: &mut SplitMix64) -> f64
where
    P: TransactionalProblem<Energy = f64>,
    Q: Proposal<P>,
{
    let mut annealer = Annealer::new(schedule(), problem).expect("finite energy");
    let mut budget = Budget::Steps(ANNEAL_STEPS);

    annealer
        .advance(problem, &mut Symmetric(proposal), rng, &mut budget)
        .expect("finite energies");

    annealer.state().energy
}

/// Anneals a scattered dungeon for [`ANNEAL_STEPS`] proposals with delta evaluation.
fn anneal_with_delta() -> f64 {
    let mut rng = SplitMix64::new(SEED);
    let mut dungeon = Dungeon::generate(&mut rng);

    run(&mut dungeon, RoomMoves, &mut rng)
}

/// Anneals a scattered dungeon for [`ANNEAL_STEPS`] proposals with copy-and-evaluate.
fn anneal_with_copies() -> f64 {
    let mut rng = SplitMix64::new(SEED);
    let mut problem = CopyFull::new(&Dungeon::generate(&mut rng));

    run(&mut problem, SameMoves, &mut rng)
}

/// Anneals a scattered dungeon for [`ANNEAL_STEPS`] proposals with apply, evaluate, undo.
fn anneal_in_place() -> f64 {
    let mut rng = SplitMix64::new(SEED);
    let mut problem = ApplyFull::new(&Dungeon::generate(&mut rng));

    run(&mut problem, SameMoves, &mut rng)
}

/// Times whole annealing runs through the kernel, proposal drawing and acceptance included.
///
/// All runs draw the same moves and make the same decisions, which is asserted first, so
/// the difference is purely the evaluation strategy.
fn anneal_runs(criterion: &mut Criterion) {
    let reference = anneal_with_delta().to_bits();

    assert_eq!(anneal_with_copies().to_bits(), reference);
    assert_eq!(anneal_in_place().to_bits(), reference);

    let mut group = criterion.benchmark_group("anneal");
    group.throughput(Throughput::Elements(u64::from(ANNEAL_STEPS)));
    group.sample_size(20);

    group.bench_function("copy_full", |bencher| bencher.iter(anneal_with_copies));
    group.bench_function("in_place_full", |bencher| bencher.iter(anneal_in_place));
    group.bench_function("in_place_delta", |bencher| bencher.iter(anneal_with_delta));

    group.finish();
}

criterion_group!(benches, evaluate, anneal_runs);
criterion_main!(benches);
