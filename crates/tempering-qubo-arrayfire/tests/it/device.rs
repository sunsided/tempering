//! The ArrayFire path against the CPU path. Compiled only where `libaf` links.

use std::sync::Once;

use planning_qubo::assignment;
use tempering::qubo::Model;
use tempering_qubo_arrayfire::arrayfire::{self, Backend};
use tempering_qubo_arrayfire::{ArrayFire, BatchEnergy, Cpu, Replicas};

use crate::support::{batch, random_assignments, random_qubo};

/// Selects the CPU backend of ArrayFire once per test binary, the one CI machines have.
fn cpu_backend() {
    static SELECT: Once = Once::new();

    SELECT.call_once(|| {
        if arrayfire::get_available_backends().contains(&Backend::CPU) {
            arrayfire::set_backend(Backend::CPU);
        }
    });
}

/// Evaluates `replicas` with `backend` and returns the fields and energies.
fn evaluate(backend: &mut impl BatchEnergy, replicas: &Replicas) -> (Vec<f32>, Vec<f32>) {
    let mut fields = vec![0.0; replicas.values().len()];
    let mut energies = vec![0.0; replicas.count()];
    backend.fields(replicas, &mut fields, &mut energies);

    (fields, energies)
}

/// Integer models give the same energies and fields, to the bit, on both paths.
#[test]
fn device_matches_cpu() {
    cpu_backend();

    for (variables, percent, count) in [(1, 100, 1), (40, 30, 16), (128, 100, 33)] {
        let model = Model::from(&random_qubo(variables, percent, 5));
        let replicas = batch(variables, &random_assignments(variables, count, 6));
        let mut device = ArrayFire::new(&model);

        let expected = evaluate(&mut Cpu::new(&model), &replicas);
        assert_eq!(evaluate(&mut device, &replicas), expected);

        let mut energies = vec![0.0; count];
        device.energies(&replicas, &mut energies);
        assert_eq!(energies, expected.1);
    }
}

/// The 8-by-8 assignment model evaluates alike on both paths.
#[test]
fn assignment_matches_cpu() {
    cpu_backend();

    let costs: Vec<Vec<i64>> = (0..8)
        .map(|task| {
            (0..8)
                .map(|agent| (task * 7 + agent * 3) % 20 + 1)
                .collect()
        })
        .collect();
    let encoding = assignment::encode(&costs, &[1; 8], 21).expect("square cost matrix");
    let model = Model::from(encoding.problem().qubo());
    let replicas = batch(64, &random_assignments(64, 64, 9));

    assert_eq!(
        evaluate(&mut ArrayFire::new(&model), &replicas),
        evaluate(&mut Cpu::new(&model), &replicas)
    );
}

/// An empty batch has no energies, and a model without variables has its offset.
#[test]
fn empty_batches_and_models() {
    cpu_backend();

    let model = Model::from(&random_qubo(4, 50, 1));
    ArrayFire::new(&model).fields(&Replicas::new(4, 0), &mut [], &mut []);

    let empty = Model::from(&random_qubo(0, 50, 1));
    let mut energies = [0.0; 2];
    ArrayFire::new(&empty).energies(&Replicas::new(0, 2), &mut energies);

    assert_eq!(energies, [17.0; 2]);
}
