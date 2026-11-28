//! Checkpoints: a run saved and restored between any two calls continues bit-identically.
//!
//! Each test drives two copies of the same run through the same budget slices. One copy is
//! written to a postcard buffer and read back after every slice, together with its
//! generators; the problem states are the caller's and are kept as they are. Both copies
//! must end in the same serialized form and the same problem states.

use core::num::NonZeroU32;

use serde::Serialize;
use serde::de::DeserializeOwned;
use temper_core::Budget;
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, FixedGeometric, Geometric, LamSwartz, Logarithmic, ParallelTempering, Symmetric,
    geometric_ladder,
};

use crate::slotting::{Slotting, UniformReassign};

/// Size of the buffer a checkpoint is written to. Large enough for every run here.
const BUFFER: usize = 1024;

/// Number of replicas of the parallel-tempering run.
const REPLICAS: usize = 4;

/// Returns the postcard form of `value`.
fn encode<T: Serialize>(value: &T) -> Encoded {
    let mut buffer = [0_u8; BUFFER];
    let length = postcard::to_slice(value, &mut buffer)
        .expect("checkpoints fit the buffer")
        .len();

    Encoded { buffer, length }
}

/// Reads a value back from its postcard form.
fn decode<T: DeserializeOwned>(bytes: &Encoded) -> T {
    postcard::from_bytes(bytes.as_slice()).expect("a checkpoint written here reads back")
}

/// Writes `value` and reads it back.
fn round_trip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    decode(&encode(value))
}

/// The postcard form of one value, in a fixed-size buffer; avoids an allocator.
struct Encoded {
    /// Storage; only the first `length` bytes are meaningful.
    buffer: [u8; BUFFER],
    /// Number of bytes written.
    length: usize,
}

impl Encoded {
    /// Returns the written bytes.
    fn as_slice(&self) -> &[u8] {
        &self.buffer[..self.length]
    }
}

/// The work-unit slices both copies of a run are advanced by. Uneven, so that proposals are
/// left pending across a checkpoint.
const SLICES: [u64; 6] = [7, 1, 13, 2, 29, 5];

/// An annealer restored after every slice of a work budget ends where the original does.
#[test]
fn an_annealer_resumes_bit_identically_from_a_checkpoint() {
    let schedule = Geometric::new(50.0_f64, 0.995).expect("valid schedule parameters");
    let mut original = Run::new(Annealer::new(schedule, &Slotting::stacked()).unwrap(), 3);
    let mut restored = Run::new(Annealer::new(schedule, &Slotting::stacked()).unwrap(), 3);
    let mut pending_seen = false;

    for slice in SLICES.into_iter().cycle().take(60) {
        original.advance(slice);
        restored.advance(slice);
        pending_seen |= restored.annealer.has_pending();
        restored.annealer = round_trip(&restored.annealer);
        restored.rng = round_trip(&restored.rng);
    }

    assert!(
        pending_seen,
        "the slices should leave a proposal pending at least once"
    );
    assert_eq!(restored.problem, original.problem);
    assert_eq!(
        encode(&restored.annealer).as_slice(),
        encode(&original.annealer).as_slice()
    );
    assert_eq!(restored.rng, original.rng);
}

/// The adaptive schedule carries its controller state through a checkpoint.
#[test]
fn an_adaptive_schedule_resumes_bit_identically() {
    let schedule = LamSwartz::with_response(20.0_f64, 2_000, 100, 50).unwrap();
    let mut original = Run::new(Annealer::new(schedule, &Slotting::stacked()).unwrap(), 11);
    let mut restored = Run::new(Annealer::new(schedule, &Slotting::stacked()).unwrap(), 11);

    for slice in SLICES.into_iter().cycle().take(60) {
        original.advance(slice);
        restored.advance(slice);
        restored.annealer = round_trip(&restored.annealer);
        restored.rng = round_trip(&restored.rng);
    }

    assert_eq!(restored.problem, original.problem);
    assert_eq!(
        encode(&restored.annealer).as_slice(),
        encode(&original.annealer).as_slice()
    );
}

/// A parallel-tempering run restored after every slice ends where the original does.
#[test]
fn a_parallel_tempering_run_resumes_bit_identically() {
    let mut original = Ladder::new(5);
    let mut restored = Ladder::new(5);

    for slice in SLICES.into_iter().cycle().take(60) {
        original.advance(slice);
        restored.advance(slice);
        restored.run = round_trip(&restored.run);
        restored.rngs = round_trip(&restored.rngs);
        restored.swap_rng = round_trip(&restored.swap_rng);
    }

    assert!(
        original.run.round() > 0,
        "the slices should complete rounds"
    );
    assert_eq!(restored.states, original.states);
    assert_eq!(
        encode(&restored.run).as_slice(),
        encode(&original.run).as_slice()
    );
    assert_eq!(restored.swap_rng, original.swap_rng);
}

/// A threaded round that fails at rung zero leaves the rungs out of phase: rung zero has
/// done nothing, the rungs above it their whole sweep. That checkpoint reads back, and the
/// restored run continues exactly like the one that was never written.
#[cfg(feature = "std")]
#[test]
fn a_tempering_run_left_out_of_phase_by_a_failed_round_resumes() {
    use temper_san::{Error, HastingsProposal, Proposed};

    use crate::slotting::Reassign;

    /// Uniform reassignment that fails once on the rung it is set to fail on.
    #[derive(Clone, Copy)]
    struct FailOnce(bool);

    impl HastingsProposal<Slotting> for FailOnce {
        fn propose<R: rand_core::Rng + ?Sized>(
            &mut self,
            problem: &Slotting,
            rng: &mut R,
        ) -> Proposed<Reassign, f64> {
            let mut proposed = Proposed::symmetric(temper_san::Proposal::propose(
                &mut UniformReassign,
                problem,
                rng,
            ));

            if core::mem::take(&mut self.0) {
                proposed.log_q_forward = f64::NEG_INFINITY;
            }

            proposed
        }
    }

    let mut original = Ladder::new(9);
    let mut proposals = core::array::from_fn(|rung| FailOnce(rung == 0));
    let failed = original.run.advance_parallel(
        &mut original.states,
        &mut proposals,
        &mut original.rngs,
        &mut original.swap_rng,
        &mut Budget::Steps(100),
    );

    let decided = |rung| {
        let stats = original.run.rung_stats(rung);
        stats.accepted + stats.rejected
    };

    assert_eq!(failed.unwrap_err(), Error::InvalidProbability);
    assert_eq!(original.run.round(), 0);
    assert_eq!(decided(0), 0);
    assert!((1..REPLICAS).all(|rung| decided(rung) == 3));

    let mut restored = Ladder {
        states: original.states.clone(),
        run: round_trip(&original.run),
        rngs: round_trip(&original.rngs),
        swap_rng: round_trip(&original.swap_rng),
    };

    original.advance(40);
    restored.advance(40);

    assert!(original.run.round() > 0, "the run should finish rounds");
    assert_eq!(restored.states, original.states);
    assert_eq!(
        encode(&restored.run).as_slice(),
        encode(&original.run).as_slice()
    );
}

/// Schedule parameters a constructor refuses are refused when read from a checkpoint too.
#[test]
fn invalid_schedules_are_refused() {
    let heating = encode(&(10.0_f64, 1.5_f64));
    let negative = encode(&-1.0_f64);
    let zero_ratio = encode(&(65_536_u64, 0_u32));

    assert!(postcard::from_bytes::<Geometric<f64>>(heating.as_slice()).is_err());
    assert!(postcard::from_bytes::<Logarithmic<f64>>(negative.as_slice()).is_err());
    assert!(postcard::from_bytes::<FixedGeometric>(zero_ratio.as_slice()).is_err());
}

/// A parallel-tempering checkpoint whose rung assignment is not a permutation is refused.
#[test]
fn a_tempering_run_with_a_broken_assignment_is_refused() {
    let ladder = Ladder::new(1);
    let mut checkpoint = encode(&ladder.run);
    let assignment = find_assignment(&checkpoint);

    checkpoint.buffer[assignment] = checkpoint.buffer[assignment + 1];

    assert!(
        postcard::from_bytes::<ParallelTempering<Slotting, REPLICAS>>(checkpoint.as_slice())
            .is_err()
    );
}

/// A parallel-tempering checkpoint with a negative or NaN rung temperature is refused.
///
/// The ladder is the first field and postcard writes an `f64` as its eight little-endian
/// bytes, so the coldest rung's temperature is the first eight bytes of the checkpoint.
#[test]
fn a_tempering_run_with_an_invalid_temperature_is_refused() {
    let ladder = Ladder::new(1);
    let fresh = encode(&ladder.run);
    assert_eq!(fresh.buffer[..8], 1.0_f64.to_le_bytes());

    for temperature in [-1.0_f64, f64::NAN] {
        let mut checkpoint = encode(&ladder.run);
        checkpoint.buffer[..8].copy_from_slice(&temperature.to_le_bytes());

        assert!(
            postcard::from_bytes::<ParallelTempering<Slotting, REPLICAS>>(checkpoint.as_slice())
                .is_err()
        );
    }
}

/// Returns the offset of the rung assignment `[0, 1, 2, 3]` in a fresh run's checkpoint.
///
/// Postcard writes small integers as single bytes, so the assignment of a fresh run is the
/// byte sequence `0 1 2 3` directly before the swap counters, which are all zero.
fn find_assignment(checkpoint: &Encoded) -> usize {
    let bytes = checkpoint.as_slice();
    let marker = [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0];

    bytes
        .windows(marker.len())
        .position(|window| window == marker)
        .expect("a fresh run's checkpoint holds the identity assignment")
}

/// An annealing run and the caller-owned values it advances with.
struct Run<S> {
    /// The problem state, owned by the caller and never serialized here.
    problem: Slotting,
    /// The run under test.
    annealer: Annealer<Slotting, S>,
    /// The generator of the proposals and decisions.
    rng: Xoshiro256PlusPlus,
}

impl<S: temper_san::Schedule<f64>> Run<S> {
    /// Creates a run from the stacked slotting with a generator seeded by `seed`.
    fn new(annealer: Annealer<Slotting, S>, seed: u64) -> Self {
        Self {
            problem: Slotting::stacked(),
            annealer,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
        }
    }

    /// Advances by a work budget of `units`.
    fn advance(&mut self, units: u64) {
        self.annealer
            .advance(
                &mut self.problem,
                &mut Symmetric(UniformReassign),
                &mut self.rng,
                &mut Budget::WorkUnits(units),
            )
            .unwrap();
    }
}

/// A parallel-tempering run and the caller-owned values it advances with.
struct Ladder {
    /// The replicas.
    states: [Slotting; REPLICAS],
    /// The run under test.
    run: ParallelTempering<Slotting, REPLICAS>,
    /// One generator per rung.
    rngs: [Xoshiro256PlusPlus; REPLICAS],
    /// The generator of the exchanges.
    swap_rng: Xoshiro256PlusPlus,
}

impl Ladder {
    /// Creates a run over stacked replicas with generators derived from `seed`.
    fn new(seed: u64) -> Self {
        let states = core::array::from_fn(|_| Slotting::stacked());
        let ladder = geometric_ladder(1.0, 80.0).unwrap();
        let sweep = NonZeroU32::new(3).expect("three is not zero");

        Self {
            run: ParallelTempering::new(ladder, sweep, &states).unwrap(),
            states,
            rngs: Xoshiro256PlusPlus::seed_from_u64(seed).streams(),
            swap_rng: Xoshiro256PlusPlus::seed_from_u64(!seed),
        }
    }

    /// Advances by a work budget of `units`.
    fn advance(&mut self, units: u64) {
        self.run
            .advance(
                &mut self.states,
                &mut [Symmetric(UniformReassign); REPLICAS],
                &mut self.rngs,
                &mut self.swap_rng,
                &mut Budget::WorkUnits(units),
            )
            .unwrap();
    }
}
