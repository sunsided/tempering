//! Tests for integer energies: the same fixture, annealed without floating point.

use proptest::prelude::{Strategy, prop_assert, prop_assert_eq, prop_oneof, proptest};
use rand_core::Rng;
use tempering::contract::{delta_residual, undo_restores};
use tempering::{
    Annealer, Evaluation, FixedGeometric, FixedTemperature, FromFn, Proposal, ReversibleProblem,
    Symmetric,
};
use tempering_core::Budget;

use crate::rng::SplitMix64;
use crate::slotting::{
    MAX_WORK, Reassign, Restore, Slotting, TASKS, UniformReassign, reassigns, seeds, slottings,
};

/// The fixture with `i64` energies and a running total it maintains itself.
///
/// The total is kept current from the delta the annealer passes to `apply`, so the move is
/// never evaluated twice. `energy` ignores the total and recomputes, which makes the two
/// comparable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counted {
    /// The wrapped slotting.
    inner: Slotting,
    /// Energy of `inner`, maintained from the deltas of applied moves.
    total: i64,
}

impl Counted {
    /// Wraps a slotting and takes its energy as the starting total.
    pub fn new(inner: Slotting) -> Self {
        let total = exact(inner.energy());

        Self { inner, total }
    }
}

impl ReversibleProblem for Counted {
    type Move = Reassign;
    type Undo = (Restore, i64);
    type Energy = i64;

    fn energy(&self) -> i64 {
        exact(self.inner.energy())
    }

    fn evaluate(&self, mv: &Reassign) -> Evaluation<i64> {
        let evaluation = self.inner.evaluate(mv);

        Evaluation::with_work(exact(evaluation.delta), evaluation.work_units)
    }

    fn apply(&mut self, mv: &Reassign, delta: i64) -> (Restore, i64) {
        let previous = self.total;
        self.total += delta;

        (self.inner.apply(mv, 0.0), previous)
    }

    fn undo(&mut self, (restore, previous): (Restore, i64)) {
        self.inner.undo(restore);
        self.total = previous;
    }
}

impl Proposal<Counted> for UniformReassign {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &Counted, rng: &mut R) -> Reassign {
        Proposal::<Slotting>::propose(self, &problem.inner, rng)
    }
}

/// Converts an integer-valued energy of the fixture to an integer.
#[expect(
    clippy::cast_possible_truncation,
    reason = "fixture energies are small integers stored in a float"
)]
fn exact(energy: f64) -> i64 {
    energy as i64
}

/// The schedule of the golden run, written with decimal numbers and built by the compiler.
const GOLDEN_SCHEDULE: FixedGeometric = match FixedGeometric::from_f64(60.0, 0.93) {
    Ok(schedule) => schedule,
    Err(_) => panic!("valid schedule parameters"),
};

/// Seed of the golden run.
const GOLDEN_SEED: u64 = 0x5EED_CAFE;

/// Number of steps in the golden run. Fits the bits of one `u64` acceptance mask.
const GOLDEN_STEPS: u32 = 64;

/// A fixed seed reproduces a recorded integer run: decisions, energies and the end state.
///
/// The recorded values are valid on every target, because nothing in this run is floating
/// point. They equal those of the floating-point golden run in `trace.rs`, which uses the
/// same seed and the same curve: over these 64 steps the two acceptance rules agree on
/// every decision. That is an observation about this run, not a guarantee. If this fails after an intentional change to the integer acceptance rule, the
/// logarithm table or the fixed-point schedule, record the new values and call the change
/// out as trace-breaking.
#[test]
fn fixed_seed_reproduces_the_integer_golden_trace() {
    let mut problem = Counted::new(Slotting::stacked());
    let mut rng = SplitMix64::new(GOLDEN_SEED);
    let mut annealer = Annealer::new(GOLDEN_SCHEDULE, &problem).unwrap();
    let mut accepted_mask = 0_u64;

    for bit in 0..GOLDEN_STEPS {
        let report = annealer
            .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
            .unwrap();
        accepted_mask |= u64::from(report.accepted) << bit;
    }

    let state = annealer.state();

    assert_eq!(accepted_mask, GOLDEN_MASK, "mask {accepted_mask:#018x}");
    assert_eq!(problem.inner.assignment(), &GOLDEN_ASSIGNMENT);
    assert_eq!(state.energy, GOLDEN_ENERGY);
    assert_eq!(state.best_energy, GOLDEN_BEST_ENERGY);
    assert_eq!(state.best_step, GOLDEN_BEST_STEP);
    assert_eq!(state.stats.uphill, GOLDEN_UPHILL);
    assert_eq!(
        annealer.temperature().to_bits(),
        GOLDEN_FINAL_TEMPERATURE,
        "temperature of step 64"
    );
}

/// Acceptance decisions of the golden run; bit `k` belongs to step `k`.
const GOLDEN_MASK: u64 = 0x9DE3_A839_9DCD_BFBF;

/// Assignment after the golden run.
const GOLDEN_ASSIGNMENT: [u8; TASKS] = [0, 3, 2, 3, 0, 0, 1, 2, 3, 1, 0, 2];

/// Current energy after the golden run.
const GOLDEN_ENERGY: i64 = 277;

/// Best energy seen during the golden run.
const GOLDEN_BEST_ENERGY: i64 = 277;

/// Step count right after the best energy was reached.
const GOLDEN_BEST_STEP: u64 = 54;

/// Number of accepted uphill moves in the golden run.
const GOLDEN_UPHILL: u64 = 3;

/// Raw fixed-point temperature of step 64, `60 · 0.93^64 · 2^16` rounded down.
const GOLDEN_FINAL_TEMPERATURE: u64 = 37_804;

/// Returns a strategy for one budget slice of any kind, small enough to force many slices.
fn slices() -> impl Strategy<Value = Budget> {
    prop_oneof![
        (0_u32..9).prop_map(Budget::Steps),
        (0_u32..9).prop_map(Budget::Evaluations),
        (0_u64..12).prop_map(Budget::WorkUnits),
    ]
}

proptest! {
    /// The running total fed by `apply` equals a full recomputation after every slice, and
    /// so does the energy the annealer tracks.
    #[test]
    fn running_total_follows_the_passed_delta(
        problem in slottings(),
        seed in seeds(),
        budgets in proptest::collection::vec(slices(), 0..30),
    ) {
        let mut problem = Counted::new(problem);
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(GOLDEN_SCHEDULE, &problem).unwrap();

        for mut budget in budgets {
            let progress = annealer
                .advance(&mut problem, &mut Symmetric(UniformReassign), &mut rng, &mut budget)
                .unwrap();

            prop_assert_eq!(problem.total, problem.energy());
            prop_assert_eq!(annealer.state().energy, problem.energy());
            prop_assert!(progress.spent.work_units <= u64::from(progress.spent.steps) * MAX_WORK);
        }
    }

    /// Slicing an integer run into arbitrary budgets does not change its path.
    #[test]
    fn slicing_does_not_change_the_integer_path(
        problem in slottings(),
        seed in seeds(),
        budgets in proptest::collection::vec(slices(), 0..40),
    ) {
        let mut sliced_problem = Counted::new(problem.clone());
        let mut sliced_rng = SplitMix64::new(seed);
        let mut sliced = Annealer::new(GOLDEN_SCHEDULE, &sliced_problem).unwrap();

        for mut budget in budgets {
            sliced
                .advance(
                    &mut sliced_problem,
                    &mut Symmetric(UniformReassign),
                    &mut sliced_rng,
                    &mut budget,
                )
                .unwrap();
        }

        let mut whole_problem = Counted::new(problem);
        let mut whole_rng = SplitMix64::new(seed);
        let mut whole = Annealer::new(GOLDEN_SCHEDULE, &whole_problem).unwrap();

        for _ in 0..sliced.state().step {
            whole
                .step(&mut whole_problem, &mut Symmetric(UniformReassign), &mut whole_rng)
                .unwrap();
        }

        prop_assert_eq!(&sliced_problem, &whole_problem);
        prop_assert_eq!(sliced.state(), whole.state());
    }

    /// Non-worsening moves are always accepted, and at zero temperature nothing else is.
    #[test]
    fn integer_decisions_follow_the_metropolis_rule(problem in slottings(), seed in seeds()) {
        let quench = FromFn(|step: u64| {
            FixedTemperature::from_integer(if step < 40 { 80 } else { 0 })
        });
        let mut problem = Counted::new(problem);
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(quench, &problem).unwrap();

        for _ in 0..80 {
            let report = annealer
                .step(&mut problem, &mut Symmetric(UniformReassign), &mut rng)
                .unwrap();

            if report.delta <= 0 {
                prop_assert!(report.accepted);
            }

            if report.temperature.is_zero() && report.delta > 0 {
                prop_assert!(!report.accepted);
            }

            prop_assert_eq!(report.energy, problem.energy());
        }
    }

    /// The contract helpers work for integer energies, with an exact zero residual.
    #[test]
    fn integer_contract_holds(problem in slottings(), mv in reassigns()) {
        let mut problem = Counted::new(problem);

        prop_assert_eq!(delta_residual(&mut problem, &mv), 0);
        prop_assert!(undo_restores(&mut problem, &mv));
    }
}

/// A long, slowly cooled integer run levels the load as well as the floating-point one.
#[test]
fn integer_run_reaches_a_level_load() {
    let schedule = FixedGeometric::from_f64(60.0, 0.995).unwrap();
    let mut problem = Counted::new(Slotting::stacked());
    let mut rng = SplitMix64::new(1);
    let mut annealer = Annealer::new(schedule, &problem).unwrap();
    let initial = annealer.state().energy;

    annealer
        .advance(
            &mut problem,
            &mut Symmetric(UniformReassign),
            &mut rng,
            &mut Budget::Steps(4_000),
        )
        .unwrap();

    // 33 units of weight over four slots: 9 + 8 + 8 + 8 is the flattest split, energy 273.
    assert_eq!(initial, 1_089);
    assert_eq!(annealer.state().best_energy, 273);
    assert!(annealer.temperature().is_zero());
}
