//! Models and samplers shared by the tests.

use planning_qubo::{Exhaustive, Qubo, Sampler, Unlimited, assignment};
use temper_san::qubo::{Annealing, Settings, Tempering};
use temper_san::rng::Xoshiro256PlusPlus;

/// The number of replicas of the tempering samplers in the tests.
pub const REPLICAS: usize = 4;

/// The annealing sampler under test, on integer coefficients.
pub type IntegerAnnealing = Annealing<Xoshiro256PlusPlus, i64>;

/// The tempering sampler under test, on integer coefficients.
pub type IntegerTempering = Tempering<Xoshiro256PlusPlus, i64, REPLICAS>;

/// An assignment model with 3 tasks and 3 agents, one of capacity 2: 11 variables with
/// slack bits.
pub fn assignment_model() -> Qubo<i64> {
    let costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]];
    let encoding = assignment::encode(&costs, &[2, 1, 1], 30).expect("rows match");

    encoding.problem().qubo().clone()
}

/// The same model with floating-point coefficients.
pub fn real_model() -> Qubo<f64> {
    let costs = [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]];
    let encoding = assignment::encode(&costs, &[2, 1, 1], 30.0).expect("rows match");

    encoding.problem().qubo().clone()
}

/// A model with 10 variables and a chain of pairs; `shift` changes the coefficients only.
pub fn chain_model(shift: i64) -> Qubo<i64> {
    let mut qubo = Qubo::new(10);
    qubo.add_offset(shift);

    for i in 0..10 {
        qubo.add_linear(i, shift - 3);
    }

    for i in 0..9 {
        qubo.add_quadratic(i, i + 1, 5 - shift);
    }

    qubo
}

/// The ground-state energy of `qubo`, by exhaustive search.
pub fn ground_energy(qubo: &Qubo<i64>) -> i64 {
    Exhaustive::new()
        .sample(qubo, Unlimited)
        .expect("few variables")
        .sample
        .energy
}

/// An annealing sampler with 50 sweeps and a fixed seed.
pub fn annealer(seed: u64) -> IntegerAnnealing {
    Annealing::new(
        Xoshiro256PlusPlus::seed_from_u64(seed),
        Settings::from_model(50),
    )
}

/// A tempering sampler with 30 sweeps per replica and a fixed seed.
pub fn temperer(seed: u64) -> IntegerTempering {
    Tempering::seeded(seed, Settings::from_model(30))
}
