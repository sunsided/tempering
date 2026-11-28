//! Tests for the apply-first path: a problem that makes a move before it can score it.

use proptest::prelude::{Strategy, prop_assert, prop_assert_eq, prop_oneof, proptest};
use rand_core::Rng;
use tempering::contract::{rollback_restores, trial_residual};
use tempering::{
    Annealer, Evaluation, FromFn, Geometric, Proposal, ReversibleProblem, Symmetric,
    TransactionalProblem,
};
use tempering_core::{Budget, Error};

use crate::rng::SplitMix64;
use crate::slotting::{Reassign, Restore, Slotting, UniformReassign, reassigns, seeds, slottings};

/// The fixture as an apply-first problem.
///
/// `begin` makes the move and reads the energy change off the load cache before and after,
/// which is how a problem behaves whose delta is only known once its caches reflect the move.
/// The trial counter makes every `begin` observable.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ApplyFirst {
    /// The wrapped slotting.
    inner: Slotting,
    /// Number of trials that are currently open. Zero whenever the annealer is not running.
    open_trials: u32,
    /// If set, the delta of every trial is reported as NaN, to provoke an error mid-trial.
    poisoned: bool,
}

impl ApplyFirst {
    /// Wraps a slotting.
    const fn new(inner: Slotting) -> Self {
        Self {
            inner,
            open_trials: 0,
            poisoned: false,
        }
    }
}

impl TransactionalProblem for ApplyFirst {
    type Move = Reassign;
    type Trial = Restore;
    type Energy = f64;

    fn energy(&self) -> f64 {
        ReversibleProblem::energy(&self.inner)
    }

    fn begin(&mut self, mv: &Reassign) -> (Restore, Evaluation<f64>) {
        let work_units = self.inner.evaluate(mv).work_units;
        let before = self.inner.cached_energy();
        let restore = self.inner.apply(mv, 0.0);
        let delta = self.inner.cached_energy() - before;

        self.open_trials += 1;

        let delta = if self.poisoned { f64::NAN } else { delta };

        (restore, Evaluation::with_work(delta, work_units))
    }

    fn commit(&mut self, _mv: &Reassign, _trial: Restore, _delta: f64) {
        self.open_trials -= 1;
    }

    fn rollback(&mut self, trial: Restore) {
        self.inner.undo(trial);
        self.open_trials -= 1;
    }
}

impl Proposal<ApplyFirst> for UniformReassign {
    fn propose<R: Rng + ?Sized>(&mut self, problem: &ApplyFirst, rng: &mut R) -> Reassign {
        Proposal::<Slotting>::propose(self, &problem.inner, rng)
    }
}

/// The schedule shared by both paths; warm enough that both outcomes occur.
fn schedule() -> Geometric<f64> {
    Geometric::new(60.0, 0.97).expect("valid schedule parameters")
}

/// Returns a strategy for one budget slice of any kind, small enough to force many slices.
fn slices() -> impl Strategy<Value = Budget> {
    prop_oneof![
        (0_u32..9).prop_map(Budget::Steps),
        (0_u32..9).prop_map(Budget::Evaluations),
        (0_u64..12).prop_map(Budget::WorkUnits),
    ]
}

proptest! {
    /// Apply-first and evaluate-first take the same decisions and end in the same state.
    #[test]
    fn both_paths_walk_the_same_trace(problem in slottings(), seed in seeds(), steps in 0_u32..200) {
        let mut evaluated = problem.clone();
        let mut evaluated_rng = SplitMix64::new(seed);
        let mut evaluating = Annealer::new(schedule(), &evaluated).unwrap();

        let mut applied = ApplyFirst::new(problem);
        let mut applied_rng = SplitMix64::new(seed);
        let mut applying = Annealer::new(schedule(), &applied).unwrap();

        for _ in 0..steps {
            let expected = evaluating
                .step(&mut evaluated, &mut Symmetric(UniformReassign), &mut evaluated_rng)
                .unwrap();
            let actual = applying
                .step(&mut applied, &mut Symmetric(UniformReassign), &mut applied_rng)
                .unwrap();

            prop_assert_eq!(actual, expected);
            prop_assert_eq!(applied.open_trials, 0);
        }

        prop_assert_eq!(&applied.inner, &evaluated);
        prop_assert_eq!(applying.state(), evaluating.state());
    }

    /// Slicing an apply-first run into arbitrary budgets does not change its path, and no
    /// call returns with a trial open or a kept proposal applied.
    #[test]
    fn slicing_does_not_change_the_apply_first_path(
        problem in slottings(),
        seed in seeds(),
        budgets in proptest::collection::vec(slices(), 0..40),
    ) {
        let mut sliced_problem = ApplyFirst::new(problem.clone());
        let mut sliced_rng = SplitMix64::new(seed);
        let mut sliced = Annealer::new(schedule(), &sliced_problem).unwrap();

        for mut budget in budgets {
            sliced
                .advance(
                    &mut sliced_problem,
                    &mut Symmetric(UniformReassign),
                    &mut sliced_rng,
                    &mut budget,
                )
                .unwrap();

            prop_assert_eq!(sliced_problem.open_trials, 0);
            prop_assert_eq!(
                sliced.state().energy.to_bits(),
                sliced_problem.energy().to_bits(),
                "a kept proposal must have been rolled back"
            );
        }

        let mut whole_problem = ApplyFirst::new(problem);
        let mut whole_rng = SplitMix64::new(seed);
        let mut whole = Annealer::new(schedule(), &whole_problem).unwrap();

        for _ in 0..sliced.state().step {
            whole
                .step(&mut whole_problem, &mut Symmetric(UniformReassign), &mut whole_rng)
                .unwrap();
        }

        prop_assert_eq!(&sliced_problem, &whole_problem);
        prop_assert_eq!(sliced.state(), whole.state());
    }

    /// The trial delta equals the difference of two full evaluations, exactly.
    #[test]
    fn trial_residual_is_zero(problem in slottings(), mv in reassigns()) {
        let mut applied = ApplyFirst::new(problem);

        prop_assert_eq!(trial_residual(&mut applied, &mv).to_bits(), 0.0_f64.to_bits());
    }

    /// A rolled-back trial leaves no trace, for both kinds of problem.
    #[test]
    fn rollback_restores_the_state(mut problem in slottings(), mv in reassigns()) {
        prop_assert!(rollback_restores(&mut problem, &mv));
        prop_assert!(rollback_restores(&mut ApplyFirst::new(problem), &mv));
    }
}

/// A failing acceptance test rolls the open trial back before the error is returned.
#[test]
fn error_inside_a_trial_rolls_it_back() {
    let mut problem = ApplyFirst::new(Slotting::stacked());
    let mut rng = SplitMix64::new(3);
    let mut annealer = Annealer::new(FromFn(|_| 30.0_f64), &problem).unwrap();
    let untouched = problem.inner.clone();
    problem.poisoned = true;

    let stepped = annealer.step(&mut problem, &mut Symmetric(UniformReassign), &mut rng);
    let advanced = annealer.advance(
        &mut problem,
        &mut Symmetric(UniformReassign),
        &mut rng,
        &mut Budget::Steps(5),
    );

    assert_eq!(stepped.unwrap_err(), Error::NonFiniteEnergy);
    assert_eq!(advanced.unwrap_err(), Error::NonFiniteEnergy);
    assert_eq!(problem.inner, untouched);
    assert_eq!(problem.open_trials, 0);
    assert_eq!(annealer.state().step, 0);
}

/// Step and evaluation budgets never begin a trial they cannot pay for.
#[test]
fn exhausted_step_budget_begins_no_trial() {
    let mut problem = ApplyFirst::new(Slotting::stacked());
    let mut rng = SplitMix64::new(11);
    let untouched_rng = rng.clone();
    let mut annealer = Annealer::new(schedule(), &problem).unwrap();

    for mut empty in [
        Budget::Steps(0),
        Budget::Evaluations(0),
        Budget::WorkUnits(0),
    ] {
        let progress = annealer
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut empty,
            )
            .unwrap();

        assert_eq!(progress.spent.steps, 0);
    }

    assert_eq!(rng, untouched_rng, "nothing may be proposed without budget");
    assert!(!annealer.has_pending());
}
