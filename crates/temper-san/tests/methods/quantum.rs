//! Simulated quantum annealing finds the ground state of a small spin glass.

use temper_san::methods::QuantumAnnealer;
use temper_san::methods::quantum::{Replicas, SparseIsing, ising_energy};
use temper_san::rng::{SplitMix64, Xoshiro256PlusPlus};
use temper_san::{Budget, FromFn};

/// Number of spins.
pub const SPINS: usize = 12;

/// Number of Trotter slices.
pub const SLICES: usize = 8;

/// A ring of spins with second-neighbour couplings of random sign, and small biases.
pub struct Glass {
    /// Bias of each spin.
    pub bias: [f64; SPINS],
    /// Row starts.
    pub starts: [usize; SPINS + 1],
    /// Couplings, four per spin.
    pub couplings: [(usize, f64); 4 * SPINS],
}

impl Glass {
    /// Creates the glass from a seed.
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut sign = || {
            if rand_core::Rng::next_u64(&mut rng) >> 63 == 1 {
                1.0
            } else {
                -1.0
            }
        };
        let near: [f64; SPINS] = core::array::from_fn(|_| sign());
        let far: [f64; SPINS] = core::array::from_fn(|_| sign() * 0.7);
        let bias = core::array::from_fn(|_| sign() * 0.1);
        let mut couplings = [(0, 0.0); 4 * SPINS];

        for i in 0..SPINS {
            let left = (i + SPINS - 1) % SPINS;
            let far_left = (i + SPINS - 2) % SPINS;
            couplings[4 * i] = ((i + 1) % SPINS, near[i]);
            couplings[4 * i + 1] = (left, near[left]);
            couplings[4 * i + 2] = ((i + 2) % SPINS, far[i]);
            couplings[4 * i + 3] = (far_left, far[far_left]);
        }

        Self {
            bias,
            starts: core::array::from_fn(|i| 4 * i),
            couplings,
        }
    }

    /// Returns the model view.
    pub fn model(&self) -> SparseIsing<'_, f64> {
        SparseIsing::new(&self.bias, &self.starts, &self.couplings).unwrap()
    }

    /// Returns the ground-state energy by enumeration.
    pub fn ground(&self) -> f64 {
        let model = self.model();

        (0..1_u32 << SPINS)
            .map(|bits| {
                let s: [i8; SPINS] =
                    core::array::from_fn(|i| if (bits >> i) & 1 == 1 { 1 } else { -1 });
                ising_energy(&model, &s)
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// The transverse field of the tests: linear from 3 to zero over the first nine tenths of
/// `sweeps`, then zero.
pub fn field(sweeps: u64) -> FromFn<impl Fn(u64) -> f64 + Copy> {
    let ramp = (sweeps * 9 / 10).max(1);

    let real = |count: u64| f64::from(u32::try_from(count).unwrap());

    FromFn(move |sweep: u64| 3.0 * (1.0 - real(sweep.min(ramp)) / real(ramp)))
}

/// Every one of ten glasses ends in its ground state.
#[test]
fn finds_ground_states() {
    for seed in 0..10 {
        let glass = Glass::new(seed);
        let model = glass.model();
        let (mut spins, mut fields, mut best) =
            ([1; SLICES * SPINS], [0.0; SLICES * SPINS], [0; SPINS]);
        let replicas = Replicas {
            spins: &mut spins,
            fields: &mut fields,
            best: &mut best,
        };
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut annealer =
            QuantumAnnealer::<_, _, SLICES>::new(&model, replicas, 0.1, field(600), 600)
                .unwrap()
                .with_global_moves();

        annealer
            .advance(&model, &mut rng, &mut Budget::Steps(u32::MAX))
            .unwrap();

        let ground = glass.ground();
        assert!(annealer.is_complete());
        assert!(
            (annealer.state().best_energy - ground).abs() < 1e-9,
            "seed {seed}: {} vs {ground}",
            annealer.state().best_energy
        );
        assert!((ising_energy(&model, annealer.best()) - ground).abs() < 1e-9);
    }
}

/// The coupling between slices grows as the field falls and is infinite without a field.
#[test]
fn coupling_grows_as_the_field_falls() {
    let glass = Glass::new(9);
    let model = glass.model();
    let (mut spins, mut fields, mut best) =
        ([1; SLICES * SPINS], [0.0; SLICES * SPINS], [0; SPINS]);
    let replicas = Replicas {
        spins: &mut spins,
        fields: &mut fields,
        best: &mut best,
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let mut annealer =
        QuantumAnnealer::<_, _, SLICES>::new(&model, replicas, 0.1, field(100), 100).unwrap();
    let mut previous = annealer.coupling();
    let sweep = u32::try_from(annealer.sweep_len()).unwrap();

    for _ in 0..100 {
        annealer
            .advance(&model, &mut rng, &mut Budget::Steps(sweep))
            .unwrap();
        let coupling = annealer.coupling();

        assert!(coupling >= previous, "{coupling} < {previous}");
        previous = coupling;
    }

    assert!(annealer.is_complete());
    assert_eq!(previous, f64::INFINITY);
}
