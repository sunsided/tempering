//! Fuzzes whole annealing runs with arbitrary problems, proposals and budget slices.
//!
//! The run is done twice: once with the whole budget and once cut into the slices the
//! fuzzer chose, with whichever budget counter it chose. Both runs see the same proposals
//! and random words, so they must end in the same state after the same number of steps.
//! Along the way no slice may be overdrawn and the energy the annealer tracks must equal
//! the energy recomputed from scratch, even when the proposal claims impossible
//! probabilities and the annealer answers with an error.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use tempering::{Annealer, Budget, FixedGeometric, FixedTemperature, StopReason};
use tempering_fuzz::capped;
use tempering_fuzz::ring::{Claimed, Ring};
use tempering_fuzz::rng::Replay;

/// Which counter the budgets of a run limit.
#[derive(Debug, Clone, Copy, Arbitrary)]
enum Counter {
    /// Budgets are [`Budget::Steps`].
    Steps,
    /// Budgets are [`Budget::Evaluations`].
    Evaluations,
    /// Budgets are [`Budget::WorkUnits`].
    WorkUnits,
}

impl Counter {
    /// Returns a budget of this kind with `amount` left.
    fn budget(self, amount: u32) -> Budget {
        match self {
            Self::Steps => Budget::Steps(amount),
            Self::Evaluations => Budget::Evaluations(amount),
            Self::WorkUnits => Budget::WorkUnits(u64::from(amount)),
        }
    }
}

/// One fuzz case: a problem, a cooling schedule, the proposal stream and the slicing.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Couplings of the ring; one spin per coupling.
    couplings: Vec<i16>,
    /// Raw Q48.16 initial temperature.
    initial: u64,
    /// Cooling ratio as a fraction of `2^32`.
    ratio: u32,
    /// Words the generator replays.
    words: Vec<u64>,
    /// Log-probability pairs the proposal claims, cycled.
    claims: Vec<(i32, i32)>,
    /// The counter the budgets limit.
    counter: Counter,
    /// The slices the budget is handed over in.
    slices: Vec<u8>,
    /// Steps after which the annealer completes on its own; zero for no limit.
    step_limit: u8,
}

/// What a run leaves behind, for comparing the two runs.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    /// The problem after the run.
    ring: Ring,
    /// Steps taken.
    steps: u64,
    /// Energy the annealer tracks.
    energy: i32,
    /// Best energy the annealer saw.
    best: i32,
    /// Whether the annealer reached its step limit or final temperature.
    complete: bool,
    /// Whether the run ended with an error.
    failed: bool,
}

/// Runs the annealer over `slices` and checks every slice on the way.
fn run(input: &Input, slices: &[u32]) -> Option<Outcome> {
    let mut ring = Ring::new(capped(&input.couplings))?;
    let schedule = FixedGeometric::new(
        FixedTemperature::from_bits(input.initial >> 16),
        input.ratio,
    )
    .ok()?;
    let mut annealer = Annealer::new(schedule, &ring).ok()?;

    if input.step_limit > 0 {
        annealer = annealer.with_step_limit(u64::from(input.step_limit));
    }

    let mut proposal = Claimed {
        claims: input.claims.clone(),
        made: 0,
    };
    let mut generator = Replay::new(&input.words);
    let mut failed = false;

    for &slice in slices {
        let supplied = input.counter.budget(slice);
        let mut budget = supplied;
        let steps_before = annealer.state().step;

        let Ok(progress) = annealer.advance(&mut ring, &mut proposal, &mut generator, &mut budget)
        else {
            failed = true;
            break;
        };
        let spent = supplied.relevant(progress.spent);

        assert!(spent <= supplied.remaining(), "the slice was overdrawn");
        assert_eq!(budget.remaining() + spent, supplied.remaining());
        assert_eq!(
            annealer.state().step - steps_before,
            u64::from(progress.spent.steps)
        );
        assert!(progress.stop != StopReason::Completed || annealer.is_complete());

        assert_eq!(annealer.state().energy, ring.recomputed_energy());
    }

    assert_eq!(annealer.state().energy, ring.recomputed_energy());
    assert!(annealer.state().best_energy <= annealer.state().energy);

    Some(Outcome {
        steps: annealer.state().step,
        energy: annealer.state().energy,
        best: annealer.state().best_energy,
        complete: annealer.is_complete(),
        ring,
        failed,
    })
}

fuzz_target!(|input: Input| {
    let slices: Vec<u32> = capped(&input.slices)
        .iter()
        .copied()
        .map(u32::from)
        .collect();
    let total: u32 = slices.iter().sum();

    let (Some(sliced), Some(whole)) = (run(&input, &slices), run(&input, &[total])) else {
        return;
    };

    // A work-unit slice smaller than one proposal makes no progress by contract, so only
    // step and evaluation budgets, which every proposal fits into, must add up exactly.
    if !matches!(input.counter, Counter::WorkUnits) && !sliced.failed && !whole.failed {
        assert_eq!(sliced, whole, "slicing the budget changed the run");
    }

    assert!(sliced.steps <= whole.steps || sliced.failed || whole.failed);
});
