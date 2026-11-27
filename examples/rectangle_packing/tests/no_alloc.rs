//! Proves that a whole annealing run performs no heap allocation.
//!
//! The library is `#![no_std]` and does not link `alloc`, so it *cannot* allocate. This test
//! covers the rest of the claim on a hosted target: the annealer, the schedule, the
//! checkpoint and the random number generator do not either. A counting allocator wraps the
//! system allocator for the whole process and the run is bracketed by a [`Region`].
//!
//! The test has no harness, because the harness itself allocates on other threads.

use std::alloc::System;

use rectangle_packing::{Atlas, Mover, Placement, RECTS, SplitMix64, cooling};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use temper_san::{Annealer, Budget, StopReason, Symmetric};

/// The process allocator, counting every call.
#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Number of proposals of the measured run.
const STEPS: u64 = 100_000;

fn main() {
    let region = Region::new(GLOBAL);

    let energy = anneal();

    let stats = region.change();
    let calls = stats.allocations + stats.reallocations + stats.deallocations;

    assert_eq!(calls, 0, "the solver touched the heap: {stats:?}");
    println!("no_alloc: {STEPS} proposals, best energy {energy}, 0 allocator calls");
}

/// Builds the instance, anneals it in budget slices, restores the best layout and returns
/// its energy. Everything lives on the stack.
fn anneal() -> f64 {
    let mut rng = SplitMix64::new(2026);
    let mut atlas = Atlas::scattered(&mut rng);
    let mut proposal = Symmetric(Mover);
    let mut annealer = Annealer::with_checkpoint(
        cooling(STEPS).unwrap(),
        &atlas,
        [Placement::default(); RECTS],
    )
    .unwrap()
    .with_step_limit(STEPS);

    loop {
        let mut slice = Budget::WorkUnits(10_000);
        let progress = annealer
            .advance(&mut atlas, &mut proposal, &mut rng, &mut slice)
            .unwrap();

        if progress.stop == StopReason::Completed {
            break;
        }
    }

    annealer.restore_best(&mut atlas);

    annealer.state().best_energy
}
