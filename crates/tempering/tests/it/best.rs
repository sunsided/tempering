//! Tests for energy tracking and best-state checkpoints.

use proptest::prelude::{prop_assert, prop_assert_eq, proptest};
use tempering::{Annealer, Geometric, ReversibleProblem, Symmetric};
use tempering_core::Budget;

use crate::rng::SplitMix64;
use crate::slotting::{Slotting, TASKS, UniformReassign, seeds, slottings};

/// A hot schedule, so that the walk leaves its best state again.
fn hot() -> Geometric<f64> {
    Geometric::new(400.0, 1.0).expect("valid schedule parameters")
}

proptest! {
    /// The tracked energy equals a full recomputation, and the best never exceeds it.
    #[test]
    fn tracked_energy_matches_full_recomputation(
        mut problem in slottings(),
        seed in seeds(),
        steps in 0_u32..300,
    ) {
        let initial = problem.energy();
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::new(hot(), &problem).unwrap();

        annealer
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut Budget::Steps(steps),
            )
            .unwrap();
        let state = annealer.state();

        prop_assert_eq!(state.energy.to_bits(), problem.energy().to_bits());
        prop_assert!(state.best_energy <= state.energy);
        prop_assert!(state.best_energy <= initial);
        prop_assert!(state.best_step <= state.step);
    }

    /// The checkpoint holds a state whose energy is the best energy, and restoring works.
    #[test]
    fn checkpoint_holds_the_best_state(
        mut problem in slottings(),
        seed in seeds(),
        steps in 0_u32..300,
    ) {
        let mut rng = SplitMix64::new(seed);
        let mut annealer = Annealer::with_checkpoint(hot(), &problem, [0; TASKS]).unwrap();

        annealer
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut Budget::Steps(steps),
            )
            .unwrap();
        let best_energy = annealer.state().best_energy;
        annealer.restore_best(&mut problem);

        prop_assert_eq!(problem.assignment(), annealer.best_snapshot());
        prop_assert_eq!(problem.energy().to_bits(), best_energy.to_bits());
        prop_assert_eq!(problem.cached_energy().to_bits(), best_energy.to_bits());
        prop_assert_eq!(annealer.state().energy.to_bits(), best_energy.to_bits());
        prop_assert!(!annealer.has_pending());
    }
}

/// The checkpoint is valid before the first step: it holds the initial state.
#[test]
fn checkpoint_starts_with_the_initial_state() {
    let problem = Slotting::stacked();
    let annealer = Annealer::with_checkpoint(hot(), &problem, [9; TASKS]).unwrap();

    assert_eq!(annealer.best_snapshot(), problem.assignment());
    assert_eq!(annealer.best().snapshot(), problem.assignment());
}

/// After an external change, `resync` adopts the new energy and a new best.
#[test]
fn resync_adopts_external_changes() {
    let mut problem = Slotting::stacked();
    let mut annealer = Annealer::with_checkpoint(hot(), &problem, [0; TASKS]).unwrap();
    let stacked_energy = annealer.state().energy;

    let spread: [u8; TASKS] = core::array::from_fn(|task| u8::try_from(task % 4).unwrap());
    problem.restore_from_assignment(spread);
    annealer.resync(&problem).unwrap();

    assert_eq!(
        annealer.state().energy.to_bits(),
        problem.energy().to_bits()
    );
    assert!(annealer.state().best_energy < stacked_energy);
    assert_eq!(annealer.best_snapshot(), &spread);
}

/// A lent buffer is valid checkpoint storage and receives the best state.
#[test]
fn checkpoint_writes_into_a_borrowed_buffer() {
    let mut problem = Slotting::stacked();
    let mut rng = SplitMix64::new(4);
    let mut buffer = [9_u8; TASKS];

    let best_energy = {
        let mut annealer = Annealer::with_checkpoint(hot(), &problem, &mut buffer).unwrap();

        annealer
            .advance(
                &mut problem,
                &mut Symmetric(UniformReassign),
                &mut rng,
                &mut Budget::Steps(200),
            )
            .unwrap();
        annealer.restore_best(&mut problem);

        assert_eq!(annealer.best_snapshot(), problem.assignment());

        annealer.state().best_energy
    };

    assert_eq!(&buffer, problem.assignment());
    assert_eq!(problem.energy().to_bits(), best_energy.to_bits());
}
