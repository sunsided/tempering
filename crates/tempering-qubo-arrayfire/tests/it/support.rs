//! Models and batches shared by the tests.

use planning_qubo::Qubo;
use rand_core::Rng;
use tempering::rng::SplitMix64;
use tempering_qubo_arrayfire::Replicas;

/// A random integer model of `variables` variables in which about `percent` of all pairs
/// are coupled, with coefficients from -20 to 20 and an offset.
pub fn random_qubo(variables: usize, percent: u32, seed: u64) -> Qubo<i64> {
    let mut rng = SplitMix64::new(seed);
    let mut qubo = Qubo::new(variables);
    qubo.add_offset(17);

    for i in 0..variables {
        qubo.add_linear(i, coefficient(&mut rng));

        for j in i + 1..variables {
            if rng.next_u32() % 100 < percent {
                qubo.add_quadratic(i, j, coefficient(&mut rng));
            }
        }
    }

    qubo
}

/// Returns a coefficient from -20 to 20.
fn coefficient(rng: &mut SplitMix64) -> i64 {
    i64::from(rng.next_u32() % 41) - 20
}

/// Returns `count` uniformly random assignments of `variables` variables.
pub fn random_assignments(variables: usize, count: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut rng = SplitMix64::new(seed);

    (0..count)
        .map(|_| (0..variables).map(|_| rng.next_u32() & 1 == 1).collect())
        .collect()
}

/// Returns the assignments as a batch of replicas.
pub fn batch(variables: usize, assignments: &[Vec<bool>]) -> Replicas {
    Replicas::from_bits(variables, assignments.iter().map(Vec::as_slice))
}

/// Returns the exact local field of variable `i` under `bits`: the energy gained by setting it.
pub fn exact_field(qubo: &Qubo<i64>, bits: &[bool], i: usize) -> i64 {
    let (mut cleared, mut set) = (bits.to_vec(), bits.to_vec());
    cleared[i] = false;
    set[i] = true;

    qubo.energy(&set) - qubo.energy(&cleared)
}

/// Returns a small exact integer as `f64`, the type to compare the `f32` results in.
pub fn small(value: i64) -> f64 {
    f64::from(i32::try_from(value).expect("test values fit in 32 bits"))
}
