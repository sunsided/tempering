//! Tests for parallel tempering: the exchange rule, determinism, budgets and the threaded
//! executor.

use core::num::NonZeroU32;

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use rand_core::Rng;
use tempering::rng::{Xoshiro128PlusPlus, Xoshiro256PlusPlus};
use tempering::{
    Evaluation, FixedTemperature, ParallelTempering, Proposal, ReversibleProblem, Stats, SwapStats,
    Symmetric, fixed_geometric_ladder, geometric_ladder,
};
use tempering_core::{Budget, Error, StopReason};

use crate::slotting::{MAX_WORK, SLOTS, Slotting, TASKS, UniformReassign, seeds};

/// Number of replicas in the slotting runs.
const REPLICAS: usize = 4;

/// Proposals per rung and round in the slotting runs.
const SWEEP: u32 = 5;

/// Proposals in one round of the slotting runs: [`REPLICAS`] times [`SWEEP`].
#[cfg(feature = "std")]
const ROUND_STEPS: u32 = 4 * SWEEP;

/// Returns `value` as a sweep length.
fn sweep(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).expect("sweep lengths in tests are not zero")
}

/// A system that sits in one of three energy levels, with energies 0, 1 and 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Levels<E> {
    /// Index of the current level. Below 3.
    level: u8,
    /// Ties the fixture to an energy type.
    unit: E,
}

/// Implements the three-level problem for an energy type with the given unit.
macro_rules! impl_levels {
    ($energy:ty) => {
        impl ReversibleProblem for Levels<$energy> {
            type Move = u8;
            type Undo = u8;
            type Energy = $energy;

            fn energy(&self) -> $energy {
                self.unit * <$energy>::from(self.level)
            }

            fn evaluate(&self, target: &u8) -> Evaluation<$energy> {
                let change = <$energy>::from(*target) - <$energy>::from(self.level);

                Evaluation::new(self.unit * change)
            }

            fn apply(&mut self, target: &u8, _delta: $energy) -> u8 {
                core::mem::replace(&mut self.level, *target)
            }

            fn undo(&mut self, previous: u8) {
                self.level = previous;
            }
        }

        impl Proposal<Levels<$energy>> for AnyLevel {
            fn propose<R: Rng + ?Sized>(&mut self, _: &Levels<$energy>, rng: &mut R) -> u8 {
                u8::try_from(rng.next_u32() % 3).expect("below three")
            }
        }
    };
}

/// Proposes one of the three levels uniformly. Symmetric.
#[derive(Debug, Clone, Copy)]
struct AnyLevel;

impl_levels!(f64);
impl_levels!(i32);

/// Returns the Boltzmann distribution over energies 0, 1, 2 at `temperature`.
fn boltzmann(temperature: f64) -> [f64; 3] {
    let weights = [0.0, 1.0, 2.0].map(|energy: f64| (-energy / temperature).exp());
    let total: f64 = weights.iter().sum();

    weights.map(|weight| weight / total)
}

/// Returns the largest deviation of visit counts from `expected` frequencies.
fn max_deviation(visits: [u32; 3], rounds: u32, expected: [f64; 3]) -> f64 {
    visits
        .iter()
        .zip(expected)
        .map(|(&count, share)| (f64::from(count) / f64::from(rounds) - share).abs())
        .fold(0.0, f64::max)
}

/// Every rung samples the Boltzmann distribution of its own temperature. A wrong exchange
/// ratio would mix the distributions of neighboring rungs.
///
/// The visit frequencies are compared with the analytic distribution, not with a recorded
/// run. The seed is fixed, so a failure is a regression of the rule and never a flake.
#[test]
fn every_rung_samples_its_own_distribution() {
    /// Number of rounds sampled.
    const ROUNDS: u32 = 150_000;
    let ladder = [0.5, 1.0, 2.5];
    let mut states = [Levels {
        level: 0,
        unit: 1.0_f64,
    }; 3];
    let mut proposals = [Symmetric(AnyLevel); 3];
    let mut rngs = Xoshiro256PlusPlus::seed_from_u64(0xB01).streams::<3>();
    let mut swap_rng = Xoshiro256PlusPlus::seed_from_u64(0x5A9);
    let mut run = ParallelTempering::new(ladder, sweep(1), &states).unwrap();
    let mut visits = [[0_u32; 3]; 3];

    for _ in 0..ROUNDS {
        run.advance(
            &mut states,
            &mut proposals,
            &mut rngs,
            &mut swap_rng,
            &mut Budget::Steps(3),
        )
        .unwrap();

        for (rung, counts) in visits.iter_mut().enumerate() {
            counts[usize::from(states[run.replica_at(rung)].level)] += 1;
        }
    }

    for (rung, counts) in visits.into_iter().enumerate() {
        let deviation = max_deviation(counts, ROUNDS, boltzmann(ladder[rung]));

        assert!(deviation < 0.01, "rung {rung}: deviation {deviation}");
    }

    assert!(run.swap_stats(0).accepted > u64::from(ROUNDS) / 8);
    assert!(run.swap_stats(1).accepted > u64::from(ROUNDS) / 8);
}

/// The integer exchange rule keeps every rung on its own distribution too.
#[test]
fn every_integer_rung_samples_its_own_distribution() {
    /// Number of rounds sampled.
    const ROUNDS: u32 = 150_000;
    /// Energy units per level, so that temperatures have room in fixed point.
    const UNIT: i32 = 4;
    let temperatures = [0.5, 1.0, 2.5];
    let ladder = temperatures.map(|value| FixedTemperature::from_f64(value * 4.0).unwrap());
    let mut states = [Levels {
        level: 0,
        unit: UNIT,
    }; 3];
    let mut proposals = [Symmetric(AnyLevel); 3];
    let mut rngs = Xoshiro128PlusPlus::seed_from_u64(0xB01).streams::<3>();
    let mut swap_rng = Xoshiro128PlusPlus::seed_from_u64(0x5A9);
    let mut run = ParallelTempering::new(ladder, sweep(1), &states).unwrap();
    let mut visits = [[0_u32; 3]; 3];

    for _ in 0..ROUNDS {
        run.advance(
            &mut states,
            &mut proposals,
            &mut rngs,
            &mut swap_rng,
            &mut Budget::Steps(3),
        )
        .unwrap();

        for (rung, counts) in visits.iter_mut().enumerate() {
            counts[usize::from(states[run.replica_at(rung)].level)] += 1;
        }
    }

    for (rung, counts) in visits.into_iter().enumerate() {
        let deviation = max_deviation(counts, ROUNDS, boltzmann(temperatures[rung]));

        assert!(deviation < 0.01, "rung {rung}: deviation {deviation}");
    }
}

/// Everything that identifies the position of a slotting run.
#[derive(Debug, Clone, PartialEq)]
struct Position {
    /// The replicas, in the caller's order.
    states: [Slotting; REPLICAS],
    /// The replica index at each rung.
    replica_at: [usize; REPLICAS],
    /// Bit patterns of the tracked energy at each rung.
    energies: [u64; REPLICAS],
    /// The counters of each rung.
    stats: [Stats; REPLICAS],
    /// The exchange counters of each neighboring pair.
    swaps: [SwapStats; REPLICAS - 1],
    /// Completed rounds.
    round: u64,
    /// Bit pattern of the best energy and the rung that saw it.
    best: (u64, usize),
    /// The generators of the rungs, then the exchange generator.
    rngs: ([Xoshiro256PlusPlus; REPLICAS], Xoshiro256PlusPlus),
}

/// A slotting run with all its arguments, so that tests can drive it in different ways.
struct Harness {
    /// The replicas.
    states: [Slotting; REPLICAS],
    /// One proposal per rung.
    proposals: [Symmetric<UniformReassign>; REPLICAS],
    /// One generator per rung.
    rngs: [Xoshiro256PlusPlus; REPLICAS],
    /// The generator of the exchanges.
    swap_rng: Xoshiro256PlusPlus,
    /// The run under test.
    run: ParallelTempering<Slotting, REPLICAS>,
}

impl Harness {
    /// Creates a run of `rounds` rounds over stacked replicas, seeded with `seed`.
    fn new(seed: u64, rounds: u64) -> Self {
        let states = core::array::from_fn(|_| Slotting::stacked());
        let ladder = geometric_ladder(1.0, 80.0).unwrap();
        let run = ParallelTempering::new(ladder, sweep(SWEEP), &states)
            .unwrap()
            .with_round_limit(rounds);

        Self {
            states,
            proposals: [Symmetric(UniformReassign); REPLICAS],
            rngs: Xoshiro256PlusPlus::seed_from_u64(seed).streams(),
            swap_rng: Xoshiro256PlusPlus::seed_from_u64(!seed),
            run,
        }
    }

    /// Advances sequentially under `budget`.
    fn advance(&mut self, budget: &mut Budget) -> StopReason {
        self.run
            .advance(
                &mut self.states,
                &mut self.proposals,
                &mut self.rngs,
                &mut self.swap_rng,
                budget,
            )
            .unwrap()
            .stop
    }

    /// Advances with the threaded executor under `budget`.
    #[cfg(feature = "std")]
    fn advance_parallel(&mut self, budget: &mut Budget) -> StopReason {
        self.run
            .advance_parallel(
                &mut self.states,
                &mut self.proposals,
                &mut self.rngs,
                &mut self.swap_rng,
                budget,
            )
            .unwrap()
            .stop
    }

    /// Returns the position of the run.
    fn position(&self) -> Position {
        Position {
            states: self.states.clone(),
            replica_at: core::array::from_fn(|rung| self.run.replica_at(rung)),
            energies: core::array::from_fn(|rung| self.run.energy(rung).to_bits()),
            stats: core::array::from_fn(|rung| *self.run.rung_stats(rung)),
            swaps: core::array::from_fn(|lower| self.run.swap_stats(lower)),
            round: self.run.round(),
            best: (self.run.best_energy().to_bits(), self.run.best_rung()),
            rngs: (self.rngs.clone(), self.swap_rng.clone()),
        }
    }
}

/// A run follows its deterministic schedule: full sweeps, alternating exchange pairs.
#[test]
fn schedule_is_deterministic() {
    /// Rounds in the run.
    const ROUNDS: u64 = 301;
    let mut harness = Harness::new(7, ROUNDS);

    assert_eq!(
        harness.advance(&mut Budget::Steps(u32::MAX)),
        StopReason::Completed
    );

    let run = &harness.run;
    assert_eq!(run.round(), ROUNDS);
    assert_eq!(run.steps(), ROUNDS * REPLICAS as u64 * u64::from(SWEEP));
    assert!(!run.has_pending());

    for rung in 0..REPLICAS {
        assert_eq!(run.rung_stats(rung).proposals(), ROUNDS * u64::from(SWEEP));
    }

    // Even rounds offer pairs (0, 1) and (2, 3); odd rounds offer pair (1, 2).
    assert_eq!(run.swap_stats(0).attempted, 151);
    assert_eq!(run.swap_stats(1).attempted, 150);
    assert_eq!(run.swap_stats(2).attempted, 151);

    let mut replicas = harness.position().replica_at;
    replicas.sort_unstable();
    assert_eq!(replicas, [0, 1, 2, 3]);

    let again = {
        let mut second = Harness::new(7, ROUNDS);
        second.advance(&mut Budget::Steps(u32::MAX));
        second.position()
    };
    assert_eq!(harness.position(), again);
}

/// The tracked energies equal a full evaluation, and tempering levels the load.
#[test]
fn tracked_energies_match_and_the_cold_rung_wins() {
    let mut harness = Harness::new(3, 600);
    harness.advance(&mut Budget::Steps(u32::MAX));

    for rung in 0..REPLICAS {
        let replica = &harness.states[harness.run.replica_at(rung)];

        assert_eq!(
            harness.run.energy(rung).to_bits(),
            ReversibleProblem::energy(replica).to_bits()
        );
    }

    assert_eq!(harness.run.best_energy().to_bits(), 273.0_f64.to_bits());
    assert!(ReversibleProblem::energy(harness.run.coldest(&harness.states)) <= 281.0);
    assert!(harness.run.rung_stats(3).uphill > harness.run.rung_stats(0).uphill);
    assert!(harness.run.swap_stats(0).accepted > 0);
}

/// A checkpoint per rung holds that rung's best state; the best of them is the global best.
#[test]
fn checkpoints_hold_the_best_state() {
    let mut states: [Slotting; REPLICAS] = core::array::from_fn(|_| Slotting::stacked());
    let mut proposals = [Symmetric(UniformReassign); REPLICAS];
    let mut rngs = Xoshiro256PlusPlus::seed_from_u64(12).streams::<REPLICAS>();
    let mut swap_rng = Xoshiro256PlusPlus::seed_from_u64(13);
    let ladder = geometric_ladder(1.0, 80.0).unwrap();
    let storage = [[0_u8; TASKS]; REPLICAS];
    let mut run = ParallelTempering::with_checkpoints(ladder, sweep(SWEEP), &states, storage)
        .unwrap()
        .with_round_limit(400);

    run.advance(
        &mut states,
        &mut proposals,
        &mut rngs,
        &mut swap_rng,
        &mut Budget::Steps(u32::MAX),
    )
    .unwrap();

    let weights = core::array::from_fn(|task| u8::try_from(task % 5 + 1).expect("small"));
    let best = Slotting::new(*run.best_snapshot(), weights);

    assert_eq!(
        ReversibleProblem::energy(&best).to_bits(),
        run.best_energy().to_bits()
    );
    assert!(
        run.best_snapshot()
            .iter()
            .all(|&slot| usize::from(slot) < SLOTS)
    );
}

/// After an external edit, a resync adopts the new energies.
#[test]
fn resync_adopts_external_changes() {
    let mut harness = Harness::new(5, 50);
    harness.advance(&mut Budget::Steps(u32::MAX));

    let edited = harness.run.replica_at(2);
    harness.states[edited].restore_from_assignment([0; TASKS]);
    harness.run.resync(&harness.states).unwrap();

    assert_eq!(
        harness.run.energy(2).to_bits(),
        ReversibleProblem::energy(&harness.states[edited]).to_bits()
    );
}

/// Invalid construction parameters are reported.
#[test]
fn invalid_parameters_are_reported() {
    let states: [Slotting; 2] = core::array::from_fn(|_| Slotting::stacked());
    let none: [Slotting; 0] = [];

    assert_eq!(
        ParallelTempering::new([1.0, -2.0], sweep(1), &states).err(),
        Some(Error::InvalidTemperature)
    );
    assert_eq!(
        ParallelTempering::new([1.0, f64::NAN], sweep(1), &states).err(),
        Some(Error::InvalidTemperature)
    );
    assert_eq!(
        ParallelTempering::new([], sweep(1), &none).err(),
        Some(Error::InvalidParameter)
    );
    assert!(fixed_geometric_ladder::<3>(FixedTemperature::ZERO, FixedTemperature::ZERO).is_err());
}

/// The threaded executor reproduces the sequential run bit for bit, for budgets that cover
/// whole rounds, parts of rounds, and work units.
#[cfg(feature = "std")]
#[test]
fn threaded_executor_matches_the_sequential_reference() {
    /// Rounds in the run.
    const ROUNDS: u64 = 120;
    let budgets = [
        Budget::Steps(u32::MAX),
        Budget::Steps(ROUND_STEPS * 3 + 7),
        Budget::Evaluations(ROUND_STEPS + 1),
        Budget::Steps(3),
        Budget::WorkUnits(55),
    ];

    for budget in budgets {
        let mut sequential = Harness::new(99, ROUNDS);
        let mut threaded = Harness::new(99, ROUNDS);

        loop {
            let mut sequential_budget = budget;
            let mut threaded_budget = budget;
            let stop = sequential.advance(&mut sequential_budget);

            assert_eq!(threaded.advance_parallel(&mut threaded_budget), stop);
            assert_eq!(threaded_budget, sequential_budget, "{budget:?}");
            assert_eq!(threaded.position(), sequential.position(), "{budget:?}");

            if stop == StopReason::Completed {
                break;
            }
        }

        assert_eq!(threaded.run.round(), ROUNDS);
    }
}

proptest! {
    /// Slicing a run into arbitrary budgets does not change its path.
    #[test]
    fn slicing_does_not_change_the_path(
        seed in seeds(),
        slices in proptest::collection::vec((0_u8..3, 1_u32..90), 1..12),
    ) {
        /// Rounds in the run.
        const ROUNDS: u64 = 25;
        let mut whole = Harness::new(seed, ROUNDS);
        whole.advance(&mut Budget::Steps(u32::MAX));

        let mut sliced = Harness::new(seed, ROUNDS);

        for (kind, amount) in slices.iter().cycle().take(4_000) {
            let mut budget = match kind {
                0 => Budget::Steps(*amount),
                1 => Budget::Evaluations(*amount),
                // A work budget below the cost of one proposal makes no progress, by
                // contract, and a run sliced into nothing else would never finish.
                _ => Budget::WorkUnits(u64::from(*amount).max(MAX_WORK)),
            };
            let before = budget.remaining();

            if sliced.advance(&mut budget) == StopReason::Completed {
                break;
            }

            prop_assert!(budget.remaining() <= before);
        }

        prop_assert!(sliced.run.is_complete());
        prop_assert_eq!(sliced.position(), whole.position());
    }
}
