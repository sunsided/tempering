//! Replay fixtures: recorded runs that every platform must reproduce.
//!
//! A fixture is a text file in `tests/fixtures` with the seed, the initial energy and, for
//! every step, the proposed move, the decision, the energy afterwards, the temperature and
//! the best energy so far. The tests run the same configuration again and compare.
//!
//! - The **integer** run uses `i64` energies and a fixed-point temperature. It contains no
//!   floating-point operation, so every target must reproduce it bit for bit.
//! - The **float** run uses `f64` energies that are not exactly representable. Proposals
//!   and decisions must match everywhere. Energies and temperatures are compared with a
//!   relative tolerance of `1e-9` by default and bit for bit when `TEMPER_REPLAY_STRICT=1`
//!   is set, which is how the nightly workflow runs it on Linux, Windows and macOS.
//!
//! The crate takes `ln` and `exp` from `libm` on every target and otherwise only adds,
//! subtracts, multiplies and divides, which IEEE 754 defines exactly. Float traces are
//! therefore expected to be bit-identical on all targets with IEEE `f64` arithmetic and
//! without contraction of multiply-add; the strict nightly run is the evidence.
//!
//! After an intentional change to proposal order, random number consumption or the
//! acceptance rule, regenerate the files with
//! `TEMPER_BLESS=1 cargo test -p temper-san --test it replay` and call the change out as
//! trace-breaking.

use rand_core::Rng;
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, Evaluation, FixedGeometric, FixedTemperature, Geometric, Proposal, ReversibleProblem,
    Schedule, Symmetric, TemperatureOf, TransactionalProblem,
};

use crate::integer::Counted;
use crate::slotting::{Reassign, Restore, SLOTS, Slotting, UniformReassign};

mod trace_file;

use trace_file::{Numbers, Record, Trace};

/// Seed of both recorded runs.
const SEED: u64 = 0x7E57_F1C5;

/// Number of steps of both recorded runs.
const STEPS: u64 = 256;

/// The fixture of the integer run.
const INTEGER_FIXTURE: &str = include_str!("../fixtures/replay_integer.trace");

/// The fixture of the float run.
const FLOAT_FIXTURE: &str = include_str!("../fixtures/replay_float.trace");

/// The slotting fixture with every energy divided by three.
///
/// Thirds are not representable in binary, so the deltas are rounded and the running energy
/// accumulates rounding like a real floating-point objective does.
#[derive(Debug, Clone, PartialEq)]
struct Thirds(Slotting);

impl ReversibleProblem for Thirds {
    type Move = Reassign;
    type Undo = Restore;
    type Energy = f64;

    fn energy(&self) -> f64 {
        ReversibleProblem::energy(&self.0) / 3.0
    }

    fn evaluate(&self, mv: &Reassign) -> Evaluation<f64> {
        let evaluation = self.0.evaluate(mv);

        Evaluation::with_work(evaluation.delta / 3.0, evaluation.work_units)
    }

    fn apply(&mut self, mv: &Reassign, _delta: f64) -> Restore {
        self.0.apply(mv, 0.0)
    }

    fn undo(&mut self, restore: Restore) {
        self.0.undo(restore);
    }
}

/// The uniform proposal of the fixture, remembering the move it drew last.
#[derive(Debug, Clone, Copy, Default)]
struct Logged {
    /// The most recent proposal; `None` before the first one.
    last: Option<Reassign>,
}

impl Logged {
    /// Returns the identifier of the last proposal: `task · SLOTS + slot`.
    fn id(self) -> u32 {
        let mv = self.last.expect("a step proposes before it reports");
        let slots = u32::try_from(SLOTS).expect("four slots");

        u32::from(mv.task) * slots + u32::from(mv.to)
    }
}

impl Proposal<Counted> for Logged {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &Counted, rng: &mut R) -> Reassign {
        *self.last.insert(UniformReassign.propose(problem, rng))
    }
}

impl Proposal<Thirds> for Logged {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &Thirds, rng: &mut R) -> Reassign {
        *self.last.insert(UniformReassign.propose(&problem.0, rng))
    }
}

/// Runs [`STEPS`] steps of an annealer and records them.
///
/// `energy_bits` and `temperature_bits` turn the numbers of the run into what the trace
/// stores, and `readable` turns the energy, temperature and best energy of a step into the
/// note at the end of its line.
fn record<P, S>(
    mut problem: P,
    schedule: S,
    energy_bits: impl Fn(P::Energy) -> u64,
    temperature_bits: impl Fn(TemperatureOf<P>) -> u64,
    readable: impl Fn(P::Energy, TemperatureOf<P>, P::Energy) -> String,
) -> Trace
where
    P: TransactionalProblem<Move = Reassign>,
    S: Schedule<TemperatureOf<P>>,
    Logged: Proposal<P>,
{
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut proposal = Symmetric(Logged::default());
    let mut annealer = Annealer::new(schedule, &problem).unwrap();
    let initial = energy_bits(annealer.state().energy);
    let mut records = Vec::new();

    for _ in 0..STEPS {
        let report = annealer
            .step(&mut problem, &mut proposal, &mut rng)
            .unwrap();
        let best = annealer.state().best_energy;

        records.push(Record {
            step: report.step,
            proposal: proposal.0.id(),
            accepted: report.accepted,
            energy: energy_bits(report.energy),
            temperature: temperature_bits(report.temperature),
            best: energy_bits(best),
            note: readable(report.energy, report.temperature, best),
        });
    }

    Trace {
        seed: SEED,
        initial,
        records,
    }
}

/// Records the integer run: `i64` energies, cooled in fixed point from 40 by 0.98 a step.
fn integer_run() -> Trace {
    let cooling = FixedGeometric::from_f64(40.0, 0.98).unwrap();

    record(
        Counted::new(Slotting::stacked()),
        cooling,
        |energy| u64::from_ne_bytes(energy.to_ne_bytes()),
        FixedTemperature::to_bits,
        |energy, temperature, best| {
            let units = temperature.to_bits() >> FixedTemperature::FRACTION_BITS;

            format!("E={energy} T~{units} best={best}")
        },
    )
}

/// Records the float run: `f64` energies in thirds, cooled from 15 to 0.05 over the run.
fn float_run() -> Trace {
    let cooling = Geometric::between(15.0, 0.05, STEPS).unwrap();

    record(
        Thirds(Slotting::stacked()),
        cooling,
        f64::to_bits,
        f64::to_bits,
        |energy, temperature, best| format!("E={energy:.6} T={temperature:.6} best={best:.6}"),
    )
}

/// Compares a run with its fixture, or rewrites the fixture if `TEMPER_BLESS` is set.
fn check(run: &Trace, fixture: &str, file: &str, title: &str, numbers: Numbers) {
    if std::env::var_os("TEMPER_BLESS").is_some() {
        let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));

        std::fs::write(&path, run.render(title)).expect("the fixture file is writable");

        return;
    }

    run.assert_replays(&Trace::parse(fixture), numbers);
}

/// The integer run reproduces its fixture bit for bit, on every target.
#[test]
fn integer_run_replays_bit_for_bit() {
    check(
        &integer_run(),
        INTEGER_FIXTURE,
        "replay_integer.trace",
        "temper-san replay fixture: slotting, i64 energies, FixedGeometric(40, 0.98), xoshiro256++",
        Numbers::Exact,
    );
}

/// The float run reproduces the proposals and decisions of its fixture, and its numbers
/// within tolerance, or bit for bit under `TEMPER_REPLAY_STRICT`.
#[test]
fn float_run_replays_its_decisions() {
    let strict = std::env::var_os("TEMPER_REPLAY_STRICT").is_some_and(|value| value == "1");
    let numbers = if strict {
        Numbers::Exact
    } else {
        Numbers::Within(1.0e-9)
    };

    check(
        &float_run(),
        FLOAT_FIXTURE,
        "replay_float.trace",
        "temper-san replay fixture: slotting in thirds, f64 energies, Geometric 15 -> 0.05, xoshiro256++",
        numbers,
    );
}

/// The runs are worth recording: both accept and reject, climb uphill at least once and
/// improve on their start.
#[test]
fn recorded_runs_exercise_the_acceptance_rule() {
    for trace in [integer_run(), float_run()] {
        let accepted = trace
            .records
            .iter()
            .filter(|record| record.accepted)
            .count();
        let last = trace.records.last().expect("a run has steps");

        assert!(accepted > 32 && accepted < trace.records.len() - 32);
        let climbs = trace
            .records
            .windows(2)
            .any(|pair| pair[1].energy > pair[0].energy);

        // Energies of both runs are positive, so their bit patterns order like the values.
        assert!(climbs, "no accepted uphill move in the run");
        assert_ne!(last.best, trace.initial);
    }
}

/// Rendering a trace and parsing it back yields the same trace.
#[test]
fn fixture_format_round_trips() {
    let trace = integer_run();

    assert_eq!(Trace::parse(&trace.render("round trip")), trace);
}

/// A changed decision or a changed number is reported; a tolerance forgives small errors
/// in numbers only.
#[test]
fn deviations_are_detected() {
    let recorded = float_run();
    let mut nudged = recorded.clone();
    let mut flipped = recorded.clone();

    nudged.records[9].energy += 1;
    flipped.records[9].accepted ^= true;

    nudged.assert_replays(&recorded, Numbers::Within(1.0e-9));
    assert!(std::panic::catch_unwind(|| nudged.assert_replays(&recorded, Numbers::Exact)).is_err());
    assert!(
        std::panic::catch_unwind(|| flipped.assert_replays(&recorded, Numbers::Within(1.0e-9)))
            .is_err()
    );
}
