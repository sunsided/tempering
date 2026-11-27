//! Tests for lexicographic energies: a hard constraint above a cost, without weights.

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use rand_core::Rng;
use temper_core::Budget;
use temper_san::contract::{delta_residual, undo_restores};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{
    Annealer, Energy, Evaluation, FixedGeometric, FixedTemperature, FromFn, Lexicographic,
    Proposal, ReversibleProblem, Schedule, StepReport, Symmetric,
};

use crate::slotting::{Reassign, Restore, SLOTS, Slotting, TASKS, reassigns, seeds, slottings};

/// Violations first, then the load imbalance.
type Score = Lexicographic<i64, 2>;

/// The slotting fixture with a hard rule on top: task `t` must not sit in slot `t % 4`.
///
/// Level zero of the energy counts tasks that break the rule, level one is the sum of
/// squared loads of the plain fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Restricted {
    /// The underlying fixture with its load cache.
    inner: Slotting,
}

impl Restricted {
    /// Returns 1 if `task` may not sit in `slot`, else 0.
    fn violation(task: u8, slot: u8) -> i64 {
        i64::from(usize::from(slot) == usize::from(task) % SLOTS)
    }

    /// Counts the tasks that break the rule, from scratch.
    fn violations(&self) -> i64 {
        (0_u8..)
            .zip(self.inner.assignment())
            .map(|(task, &slot)| Self::violation(task, slot))
            .sum()
    }
}

/// Converts an integer-valued fixture energy to an integer.
#[expect(
    clippy::cast_possible_truncation,
    reason = "fixture energies are small non-negative integers stored in a float"
)]
fn exact(energy: f64) -> i64 {
    energy as i64
}

impl ReversibleProblem for Restricted {
    type Move = Reassign;
    type Undo = Restore;
    type Energy = Score;

    fn energy(&self) -> Score {
        Lexicographic([
            self.violations(),
            exact(ReversibleProblem::energy(&self.inner)),
        ])
    }

    fn evaluate(&self, mv: &Reassign) -> Evaluation<Score> {
        let from = self.inner.assignment()[usize::from(mv.task)];
        let violations = Self::violation(mv.task, mv.to) - Self::violation(mv.task, from);

        Evaluation::new(Lexicographic([violations, exact(self.inner.delta(*mv))]))
    }

    fn apply(&mut self, mv: &Reassign, _delta: Score) -> Restore {
        self.inner.apply(mv, 0.0)
    }

    fn undo(&mut self, undo: Restore) {
        self.inner.undo(undo);
    }
}

/// Picks a task and a target slot uniformly and independently. Symmetric.
struct Uniform;

impl Proposal<Restricted> for Uniform {
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &Restricted, rng: &mut R) -> Reassign {
        let task = u8::try_from(rng.next_u32() % 12).expect("below twelve");
        let to = u8::try_from(rng.next_u32() % 4).expect("below four");

        Reassign { task, to }
    }
}

/// Cooling of the cost level in the tests.
const COST_COOLING: FixedGeometric = match FixedGeometric::from_f64(60.0, 0.998) {
    Ok(schedule) => schedule,
    Err(_) => panic!("valid schedule parameters"),
};

/// The stacked fixture breaks the rule three times: tasks 0, 4 and 8 sit in slot zero.
fn stacked() -> Restricted {
    Restricted {
        inner: Slotting::stacked(),
    }
}

/// With the hard level frozen, violations only ever go down, and the cost is annealed
/// among the states that are left.
#[test]
fn frozen_hard_level_never_gives_ground() {
    let mut problem = stacked();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1E);
    let schedule = FromFn(|step| [FixedTemperature::ZERO, COST_COOLING.temperature(step)]);
    let mut annealer = Annealer::new(schedule, &problem).unwrap();
    let mut cost_rose_while_feasible = false;

    assert_eq!(annealer.state().energy.0[0], 3);

    annealer
        .advance_with(
            &mut problem,
            &mut Symmetric(Uniform),
            &mut rng,
            &mut Budget::Steps(6_000),
            &mut |report: &StepReport<Score>| {
                assert!(!report.accepted || report.delta.0[0] <= 0);
                cost_rose_while_feasible |=
                    report.accepted && report.delta.0[1] > 0 && report.delta.0[0] == 0;
            },
        )
        .unwrap();

    let state = annealer.state();
    assert_eq!(state.best_energy.0[0], 0, "violations remain");
    assert!(
        state.best_energy.0[1] <= 281,
        "cost {}",
        state.best_energy.0[1]
    );
    assert!(cost_rose_while_feasible, "the cost level was not annealed");
    assert_eq!(state.energy, ReversibleProblem::energy(&problem));
}

/// With every level annealed, the run may give up feasibility early and still ends
/// feasible, because the best state is the lexicographic minimum.
#[test]
fn annealed_hard_level_recovers() {
    let mut problem = stacked();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1E);
    let hard = FixedGeometric::from_f64(2.0, 0.998).unwrap();
    let mut annealer = Annealer::new([hard, COST_COOLING], &problem).unwrap();
    let mut violations_rose = false;

    annealer
        .advance_with(
            &mut problem,
            &mut Symmetric(Uniform),
            &mut rng,
            &mut Budget::Steps(8_000),
            &mut |report: &StepReport<Score>| {
                violations_rose |= report.accepted && report.delta.0[0] > 0;
            },
        )
        .unwrap();

    assert!(violations_rose, "the hard level was never relaxed");
    assert_eq!(annealer.state().best_energy.0[0], 0);
    assert!(annealer.state().best_energy.0[1] <= 281);
}

/// A lexicographic hill climber and threshold accepting use the deciding level too.
#[test]
fn other_rules_decide_on_the_first_changed_level() {
    let mut problem = stacked();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
    let mut climber = Annealer::hill_climbing(&problem).unwrap();

    for _ in 0..2_000 {
        let report = climber
            .step(&mut problem, &mut Symmetric(Uniform), &mut rng)
            .unwrap();

        assert_eq!(report.accepted, report.delta <= Score::ZERO);
    }

    assert_eq!(climber.state().energy.0[0], 0);

    let tolerance = [FixedTemperature::ZERO, FixedTemperature::from_integer(6)];
    let mut tolerant = Annealer::threshold_accepting(FromFn(|_| tolerance), &problem).unwrap();

    for _ in 0..500 {
        let report = tolerant
            .step(&mut problem, &mut Symmetric(Uniform), &mut rng)
            .unwrap();
        let [violations, cost] = report.delta.0;
        let expected = violations < 0 || (violations == 0 && cost <= 6);

        assert_eq!(report.accepted, expected);
    }
}

proptest! {
    /// The lexicographic delta agrees with the full energy on every level, and undo is
    /// exact.
    #[test]
    fn lexicographic_contract_holds(inner in slottings(), mv in reassigns()) {
        let mut problem = Restricted { inner };

        prop_assert_eq!(delta_residual(&mut problem, &mv), Score::ZERO);
        prop_assert!(undo_restores(&mut problem, &mv));
    }

    /// The tracked energy stays equal to a full evaluation, level by level.
    #[test]
    fn tracked_levels_match_a_full_evaluation(inner in slottings(), seed in seeds()) {
        let mut problem = Restricted { inner };
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let hard = FixedGeometric::from_f64(3.0, 0.97).unwrap();
        let mut annealer = Annealer::new([hard, COST_COOLING], &problem).unwrap();

        annealer
            .advance(&mut problem, &mut Symmetric(Uniform), &mut rng, &mut Budget::Steps(150))
            .unwrap();

        prop_assert_eq!(annealer.state().energy, ReversibleProblem::energy(&problem));
        prop_assert!(annealer.state().best_energy <= annealer.state().energy);
        prop_assert!(TASKS == 12);
    }
}
