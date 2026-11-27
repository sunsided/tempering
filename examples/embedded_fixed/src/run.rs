//! The annealing run itself, sliced into ticks the way a firmware main loop would do it.

use temper_sa::{
    AnnealState, Annealer, Budget, Checkpoint, Error, Geometric, StopReason, Symmetric,
};

use crate::digest::Fnv1a;
use crate::proposal::UniformReassign;
use crate::rng::XorShift32;
use crate::tasks::TASKS;
use crate::timetable::Timetable;

/// Number of proposals processed per tick.
///
/// A firmware would call the annealer once per main-loop iteration or timer period and do its
/// other work in between. The result does not depend on this value.
pub const TICK_STEPS: u32 = 32;

/// Seed of the golden runs.
pub const SEED: u32 = 0x5EED_CAFE;

/// Temperature at step zero, in energy units: hot enough to accept most balancing moves.
const INITIAL_TEMPERATURE: f32 = 150.0;

/// Cooling factor per step. The temperature is about 4 after 512 steps and 0.1 after 1024.
const COOLING_RATIO: f32 = 0.993;

/// The annealer of this example: checkpoints the best timetable into a second buffer.
type TimetableAnnealer<'a> =
    Annealer<Timetable<'a>, Geometric<f32>, Checkpoint<&'a mut [u8; TASKS]>>;

/// What a finished run looks like from the outside.
///
/// All fields are integers, so two outcomes are equal exactly if the runs agree bit for bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// Number of proposals processed.
    pub steps: u64,
    /// Energy of the state the run ended in, recomputed from scratch.
    pub final_energy: i32,
    /// Energy of the best state, recomputed from scratch after restoring it.
    pub best_energy: i32,
    /// Step count right after the best state was reached.
    pub best_step: u64,
    /// Number of accepted proposals, including no-op moves.
    pub accepted: u64,
    /// Number of accepted proposals that increased the energy.
    pub uphill: u64,
    /// Highest slot load of the best state.
    pub peak_load: u16,
    /// Number of conflicting pairs sharing a slot in the best state.
    pub conflicts: u32,
    /// Checksum over the annealer state and the assignment after every tick, see [`anneal`].
    pub digest: u32,
}

/// Anneals the task schedule for `steps` proposals and leaves the best timetable in `state`.
///
/// `state` and `best` are the only working memory of the run besides a few words on the
/// stack: `state` holds the timetable being modified in place, `best` receives a copy of
/// every new best timetable. Both are overwritten; their previous contents do not matter. On
/// return, both hold the best timetable found.
///
/// The run starts with every task in slot zero and proceeds in ticks of [`TICK_STEPS`]
/// proposals. After every tick, the annealer's counters, its tracked `f32` energies as raw
/// bits and the whole assignment are folded into [`Outcome::digest`], so one diverging
/// decision anywhere in the run changes the digest.
///
/// # Errors
///
/// Does not fail for this fixed instance. The signature forwards [`Error`] from the schedule
/// and the annealer, so the firmware contains no `unwrap` and no panic path of its own.
pub fn anneal<'a>(
    state: &'a mut [u8; TASKS],
    best: &'a mut [u8; TASKS],
    seed: u32,
    steps: u64,
) -> Result<Outcome, Error> {
    let mut timetable = Timetable::stacked(state);
    let mut rng = XorShift32::new(seed);
    let mut proposal = Symmetric(UniformReassign);
    let schedule = Geometric::new(INITIAL_TEMPERATURE, COOLING_RATIO)?;
    let mut annealer: TimetableAnnealer<'a> =
        Annealer::with_checkpoint(schedule, &timetable, best)?.with_step_limit(steps);
    let mut digest = Fnv1a::new();

    loop {
        let mut tick = Budget::Steps(TICK_STEPS);
        let progress = annealer.advance(&mut timetable, &mut proposal, &mut rng, &mut tick)?;
        fold_tick(&mut digest, annealer.state(), &timetable);

        if progress.stop == StopReason::Completed {
            break;
        }
    }

    let final_energy = timetable.full_energy();
    annealer.restore_best(&mut timetable);

    Ok(summarize(
        annealer.state(),
        &timetable,
        final_energy,
        digest,
    ))
}

/// Folds what is observable after one tick into the digest.
fn fold_tick(digest: &mut Fnv1a, state: &AnnealState<f32>, timetable: &Timetable<'_>) {
    digest.write_u64(state.step);
    digest.write_u32(state.energy.to_bits());
    digest.write_u32(state.best_energy.to_bits());
    digest.write_u64(state.best_step);
    digest.write_u64(state.stats.accepted);
    digest.write_u64(state.stats.uphill);
    digest.write(timetable.assignment());
}

/// Builds the outcome from the annealer's counters and the restored best timetable.
fn summarize(
    state: &AnnealState<f32>,
    best: &Timetable<'_>,
    final_energy: i32,
    digest: Fnv1a,
) -> Outcome {
    Outcome {
        steps: state.step,
        final_energy,
        best_energy: best.full_energy(),
        best_step: state.best_step,
        accepted: state.stats.accepted,
        uphill: state.stats.uphill,
        peak_load: best.peak_load(),
        conflicts: best.conflicts(),
        digest: digest.finish(),
    }
}
