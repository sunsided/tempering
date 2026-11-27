//! The driver: anneal a dungeon within a step budget, checking the bookkeeping on the way.

use rand_core::Rng;
use temper_san::{Annealer, Budget, Checkpoint, Error, Geometric, Progress, Stats, Symmetric};

use crate::ROOMS;
use crate::dungeon::Dungeon;
use crate::energy::{Breakdown, Room};
use crate::moves::RoomMoves;

/// Number of proposals between two consistency checks in debug builds.
pub const CHECK_INTERVAL: u32 = 1024;

/// The annealer type of the example: geometric cooling, best layout kept in a checkpoint.
pub type DungeonAnnealer = Annealer<Dungeon, Geometric<f64>, Checkpoint<[Room; ROOMS]>>;

/// The parameters of one annealing run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Total number of proposals: the "defined budget" of the example.
    pub steps: u64,
    /// Temperature of the first proposal, in energy units.
    pub initial_temperature: f64,
    /// Factor applied to the temperature per proposal. In `(0, 1]`.
    pub cooling: f64,
}

impl Default for Settings {
    /// 200 000 proposals, cooling from a temperature of 40 down to about 0.1.
    ///
    /// An uphill step of 40 is five overlapping cells; early on those are accepted about one
    /// time in three. At 0.1 even a single extra corridor cell is practically never accepted.
    fn default() -> Self {
        Self {
            steps: 200_000,
            initial_temperature: 40.0,
            cooling: 0.999_97,
        }
    }
}

/// What a run achieved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Energy terms of the layout the run started from.
    pub initial: Breakdown,
    /// Energy terms of the best layout found, which the dungeon is left in.
    pub best: Breakdown,
    /// Proposal index right after which the best layout was reached.
    pub best_step: u64,
    /// Proposals processed.
    pub steps: u64,
    /// Energy terms visited over the whole run, as charged by
    /// [`Evaluation::work_units`](temper_san::Evaluation::work_units).
    pub terms_visited: u64,
    /// Acceptance counters.
    pub stats: Stats,
}

/// Anneals `dungeon` in place for [`Settings::steps`] proposals and leaves it in the best
/// layout found.
///
/// The run is cut into slices of at most [`CHECK_INTERVAL`] proposals. In debug builds
/// every slice, including a shorter last one, ends with [`assert_bookkeeping`]; release
/// builds do not contain the check. The bookkeeping is exact after every single proposal,
/// so the check may run at any step count. The slicing itself does not influence the
/// result, see [`Annealer::advance`].
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if the settings do not describe a valid cooling
/// schedule. Energies and temperatures of this example are always finite, so no other error
/// occurs.
///
/// # Panics
///
/// In debug builds, panics if the incrementally tracked energy or a cache disagrees with a
/// full recomputation. That would be a bug in the delta code.
pub fn anneal<R: Rng + ?Sized>(
    dungeon: &mut Dungeon,
    rng: &mut R,
    settings: &Settings,
) -> Result<Outcome, Error> {
    let initial = dungeon.breakdown();
    let mut annealer = new_annealer(dungeon, settings)?;
    let mut proposal = Symmetric(RoomMoves);
    let mut terms_visited = 0;

    loop {
        let mut slice = Budget::Steps(CHECK_INTERVAL);
        let progress = annealer.advance(dungeon, &mut proposal, rng, &mut slice)?;
        terms_visited += progress.spent.work_units;

        // Compiled out of release builds: the oracle is what the delta code exists to avoid.
        #[cfg(debug_assertions)]
        assert_bookkeeping(&annealer, dungeon);

        if is_done(&progress) {
            break;
        }
    }

    annealer.restore_best(dungeon);

    Ok(Outcome {
        initial,
        best: dungeon.breakdown(),
        best_step: annealer.state().best_step,
        steps: annealer.state().step,
        terms_visited,
        stats: annealer.state().stats,
    })
}

/// Creates the annealer for `dungeon` with the schedule and step limit from `settings`.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if the settings do not describe a valid cooling
/// schedule.
pub fn new_annealer(dungeon: &Dungeon, settings: &Settings) -> Result<DungeonAnnealer, Error> {
    let schedule = Geometric::new(settings.initial_temperature, settings.cooling)?;
    let annealer = Annealer::with_checkpoint(schedule, dungeon, *dungeon.rooms())?;

    Ok(annealer.with_step_limit(settings.steps))
}

/// Checks the incremental bookkeeping against the full-energy oracle.
///
/// The annealer's running energy is the initial energy plus every accepted delta. All
/// energies of this example are integers, so it must *equal* a full recomputation, with no
/// tolerance. The dungeon's caches must equal a rebuild from the rooms.
///
/// # Panics
///
/// Panics if either check fails, in release builds too: this function uses `assert!`. It
/// is [`anneal`] that calls it in debug builds only.
pub fn assert_bookkeeping(annealer: &DungeonAnnealer, dungeon: &Dungeon) {
    let tracked = annealer.state().energy;
    let recomputed = f64::from(dungeon.full_energy());
    let step = annealer.state().step;

    assert!(
        tracked.to_bits() == recomputed.to_bits(),
        "after {step} steps the tracked energy {tracked} differs from the oracle {recomputed}",
    );
    assert!(
        dungeon.caches_are_consistent(),
        "after {step} steps a cache differs from its rebuild",
    );
}

/// Returns `true` once the step limit ended the run.
const fn is_done(progress: &Progress) -> bool {
    progress.is_finished()
}
