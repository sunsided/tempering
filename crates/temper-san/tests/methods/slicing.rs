//! Every driver takes the same path whether it runs in one call or in many small slices.

use temper_core::StopReason;
use temper_san::methods::basin::Settings;
use temper_san::methods::quantum::Replicas;
use temper_san::methods::{BasinHopping, QuantumAnnealer, TabuSearch};
use temper_san::moves::{Reversals, Swaps};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Budget, Symmetric};

use crate::problems::{CITIES, Chain, Flip, Rastrigin, Ring, SPINS};

/// Runs `advance` with a fresh work-unit budget of `size` until it reports completion.
fn in_slices(size: u64, mut advance: impl FnMut(&mut Budget) -> StopReason) {
    for _ in 0..1_000_000 {
        if advance(&mut Budget::WorkUnits(size)) == StopReason::Completed {
            return;
        }
    }

    panic!("the run did not complete");
}

/// Basin hopping.
#[test]
fn basin_hopping() {
    let run = |sliced: bool| {
        let mut ring = Ring::scrambled();
        let mut random = Xoshiro256PlusPlus::seed_from_u64(1);
        let settings = Settings {
            temperature: 0.3,
            kicks: 2,
            patience: 20,
            max_descent: 100,
        };
        let mut hopping = BasinHopping::new(settings, &ring, [0; CITIES])
            .unwrap()
            .with_hop_limit(10);
        let mut advance = |budget: &mut Budget| {
            hopping
                .advance(&mut ring, &mut Swaps, &mut Reversals, &mut random, budget)
                .unwrap()
                .stop
        };

        if sliced {
            in_slices(13, &mut advance);
        } else {
            advance(&mut Budget::Steps(u32::MAX));
        }

        (*hopping.state(), ring.order)
    };

    assert_eq!(run(false), run(true));
}

/// Tabu search.
#[test]
fn tabu_search() {
    let run = |sliced: bool| {
        let mut ring = Ring::scrambled();
        let mut random = Xoshiro256PlusPlus::seed_from_u64(2);
        let mut search = TabuSearch::<_, _, 5>::new(6, crate::tabu::key, &ring)
            .unwrap()
            .with_iteration_limit(40);
        let mut advance = |budget: &mut Budget| {
            search
                .advance(&mut ring, &mut Reversals, &mut random, budget)
                .unwrap()
                .stop
        };

        if sliced {
            in_slices(13, &mut advance);
        } else {
            advance(&mut Budget::Steps(u32::MAX));
        }

        (*search.state(), ring.order)
    };

    assert_eq!(run(false), run(true));
}

/// Population annealing.
#[test]
fn population_annealing() {
    let run = |sliced: bool| {
        let mut chains = [Chain([1; SPINS]); crate::population::REPLICAS];
        let mut annealing = crate::population::run(&chains);
        let mut random = Xoshiro256PlusPlus::seed_from_u64(3);
        let mut advance = |budget: &mut Budget| {
            annealing
                .advance(&mut chains, &mut Symmetric(Flip), &mut random, budget)
                .unwrap()
                .stop
        };

        // A resampling step copies every replica, so a slice must be able to pay for that.
        if sliced {
            in_slices(300, &mut advance);
        } else {
            advance(&mut Budget::Steps(u32::MAX));
        }

        (*annealing.state(), chains)
    };

    let (whole, whole_chains) = run(false);
    let (sliced, sliced_chains) = run(true);
    assert_eq!(whole.energies, sliced.energies);
    assert_eq!(
        whole.ln_partition_ratio.to_bits(),
        sliced.ln_partition_ratio.to_bits()
    );
    assert_eq!(whole_chains, sliced_chains);
}

/// ASA, including its re-annealing points.
#[test]
fn asa() {
    let run = |sliced: bool| {
        let mut point = Rastrigin([4.5, -4.5]);
        let mut asa = crate::asa::run(&point);
        let mut random = Xoshiro256PlusPlus::seed_from_u64(4);
        let mut advance =
            |budget: &mut Budget| asa.advance(&mut point, &mut random, budget).unwrap().stop;

        if sliced {
            in_slices(13, &mut advance);
        } else {
            advance(&mut Budget::Steps(u32::MAX));
        }

        (*asa.annealer().state(), asa.reanneals(), point)
    };

    assert_eq!(run(false), run(true));
}

/// Simulated quantum annealing.
#[test]
fn quantum_annealing() {
    use crate::quantum::{Glass, SLICES, SPINS as GLASS};

    let glass = Glass::new(1);
    let model = glass.model();
    let run = |sliced: bool| {
        let (mut spins, mut fields, mut best) =
            ([1; SLICES * GLASS], [0.0; SLICES * GLASS], [0; GLASS]);
        let replicas = Replicas {
            spins: &mut spins,
            fields: &mut fields,
            best: &mut best,
        };
        let mut random = Xoshiro256PlusPlus::seed_from_u64(5);
        let mut annealer = QuantumAnnealer::<_, _, SLICES>::new(
            &model,
            replicas,
            0.1,
            crate::quantum::field(50),
            50,
        )
        .unwrap();
        let mut advance =
            |budget: &mut Budget| annealer.advance(&model, &mut random, budget).unwrap().stop;

        if sliced {
            in_slices(13, &mut advance);
        } else {
            advance(&mut Budget::Steps(u32::MAX));
        }

        let state = *annealer.state();
        (state, spins)
    };

    assert_eq!(run(false), run(true));
}
