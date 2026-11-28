//! Population annealing estimates the free energy of an Ising ring.

use temper_san::methods::PopulationAnnealing;
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Budget, Geometric, Symmetric};

use crate::problems::{Chain, Flip, SPINS};

/// Number of replicas.
pub const REPLICAS: usize = 256;

/// Creates the run used by the tests: 16 stages from temperature 4 to 0.5.
pub fn run(
    chains: &[Chain; REPLICAS],
) -> PopulationAnnealing<Chain, Geometric<f64>, [i8; SPINS], REPLICAS> {
    let schedule = Geometric::between(4.0, 0.5, 15).unwrap();

    PopulationAnnealing::new(schedule, 16, 20, chains, [[0; SPINS]; REPLICAS]).unwrap()
}

/// The estimate of `ln(Z(β_last) / Z(β_first))` matches exact enumeration.
#[test]
fn free_energy_matches_enumeration() {
    let mut chains = [Chain([1; SPINS]); REPLICAS];

    // Start near equilibrium at the hot first temperature, where it is nearly uniform.
    for (index, chain) in chains.iter_mut().enumerate() {
        chain.0 = core::array::from_fn(|bit| {
            if ((index * 37) >> bit) & 1 == 1 {
                1
            } else {
                -1
            }
        });
    }

    let mut annealing = run(&chains);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let first = annealing.temperature();

    annealing
        .advance(
            &mut chains,
            &mut Symmetric(Flip),
            &mut rng,
            &mut Budget::Steps(u32::MAX),
        )
        .unwrap();

    let last = annealing.temperature();
    let exact = Chain::ln_partition(1.0 / last) - Chain::ln_partition(1.0 / first);
    let estimate = annealing.state().ln_partition_ratio;

    assert!(annealing.is_complete());
    assert!(
        (estimate - exact).abs() < 0.15,
        "estimate {estimate}, exact {exact}"
    );
    assert_eq!(
        annealing.state().best_energy,
        -f64::from(u8::try_from(SPINS).unwrap())
    );
    assert!(annealing.state().survivors > REPLICAS / 4);
}
