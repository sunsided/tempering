//! Golden-seed determinism: one seed, one run, bit for bit.

use rectangle_packing::{Atlas, Mover, Placement, RECTS, SplitMix64, cooling};
use temper_san::{Annealer, Budget, EnergyOnly, Geometric, ReversibleProblem, Stats, Symmetric};

/// Number of proposals of the golden run.
const STEPS: u64 = 50_000;

/// Seed of the golden run.
const SEED: u64 = 0x5EED_CAFE;

/// Everything observable about a finished run.
#[derive(Debug, PartialEq)]
struct Outcome {
    /// Bit pattern of the final energy.
    energy: u64,
    /// Bit pattern of the best energy.
    best_energy: u64,
    /// Step at which the best energy was reached.
    best_step: u64,
    /// The outcome counters.
    stats: Stats,
    /// FNV-1a hash over all final placements.
    layout: u64,
}

/// Runs the golden configuration in slices of the given budget and collects the outcome.
///
/// Checks after every slice that the energy tracked from deltas equals the oracle.
fn run(slice: impl Fn() -> Budget) -> Outcome {
    let mut rng = SplitMix64::new(SEED);
    let mut atlas = Atlas::scattered(&mut rng);
    let mut proposal = Symmetric(Mover);
    let mut annealer: Annealer<Atlas, Geometric<f64>, EnergyOnly> =
        Annealer::new(cooling(STEPS).unwrap(), &atlas)
            .unwrap()
            .with_step_limit(STEPS);

    while !annealer.is_complete() {
        let mut budget = slice();
        annealer
            .advance(&mut atlas, &mut proposal, &mut rng, &mut budget)
            .unwrap();

        assert_eq!(annealer.state().energy.to_bits(), atlas.energy().to_bits());
    }

    assert!(atlas.caches_are_consistent());

    let state = annealer.state();

    Outcome {
        energy: state.energy.to_bits(),
        best_energy: state.best_energy.to_bits(),
        best_step: state.best_step,
        stats: state.stats,
        layout: layout_hash(atlas.placements()),
    }
}

/// Hashes placements with FNV-1a, which is defined by integer arithmetic alone.
fn layout_hash(placements: &[Placement; RECTS]) -> u64 {
    placements
        .iter()
        .flat_map(|placement| [placement.x, placement.y, u16::from(placement.rotated)])
        .flat_map(u16::to_le_bytes)
        .fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
        })
}

/// The recorded run. A change here means the move kernel, the energy, the acceptance rule
/// or the random stream changed; none of that should happen by accident.
#[test]
fn golden_seed_reproduces_the_recorded_run() {
    let outcome = run(|| Budget::Steps(u32::MAX));

    assert_eq!(
        outcome,
        Outcome {
            energy: 578_721.0_f64.to_bits(),
            best_energy: 578_721.0_f64.to_bits(),
            best_step: 49_908,
            stats: Stats {
                accepted: 27_979,
                rejected: 22_021,
                uphill: 683,
                new_bests: 366,
            },
            layout: 0x1677_7746_44B3_D96E,
        }
    );
}

/// The same run cut into step slices, evaluation slices and work-unit slices takes the same
/// path as the uncut one.
#[test]
fn slicing_does_not_change_the_run() {
    let uncut = run(|| Budget::Steps(u32::MAX));

    assert_eq!(run(|| Budget::Steps(97)), uncut);
    assert_eq!(run(|| Budget::Evaluations(1_000)), uncut);
    assert_eq!(run(|| Budget::WorkUnits(4_096)), uncut);
}
