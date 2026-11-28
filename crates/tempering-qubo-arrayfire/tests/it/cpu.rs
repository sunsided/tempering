//! The CPU path against the energies of `planning-qubo`.

use tempering::qubo::Model;
use tempering_qubo_arrayfire::{BatchEnergy, Cpu, Replicas};

use crate::support::{batch, exact_field, random_assignments, random_qubo, small};

/// Energies and fields equal the exact values of the QUBO for every replica.
#[test]
fn cpu_matches_the_qubo() {
    let qubo = random_qubo(40, 30, 3);
    let assignments = random_assignments(40, 16, 4);
    let replicas = batch(40, &assignments);
    let mut cpu = Cpu::new(Model::from(&qubo));

    let mut energies = vec![0.0; 16];
    let mut fields = vec![0.0; 40 * 16];
    let mut only_energies = vec![0.0; 16];
    cpu.fields(&replicas, &mut fields, &mut energies);
    cpu.energies(&replicas, &mut only_energies);

    for (replica, bits) in assignments.iter().enumerate() {
        let exact = qubo.energy(bits);
        assert_eq!(
            f64::from(energies[replica]),
            small(exact),
            "replica {replica}"
        );
        assert_eq!(only_energies[replica], energies[replica]);

        for i in 0..40 {
            let field = f64::from(fields[replica * 40 + i]);
            assert_eq!(
                field,
                small(exact_field(&qubo, bits, i)),
                "replica {replica}, {i}"
            );
        }
    }
}

/// A batch of a different model is refused.
#[test]
#[should_panic(expected = "the replicas must have the variables of the model")]
fn foreign_replicas_panic() {
    let model = Model::from(&random_qubo(4, 50, 1));
    Cpu::new(&model).energies(&Replicas::new(5, 1), &mut [0.0]);
}

/// A fields buffer of the wrong size is refused.
#[test]
#[should_panic(expected = "one field per variable and replica")]
fn short_fields_panic() {
    let model = Model::from(&random_qubo(4, 50, 1));
    Cpu::new(&model).fields(&Replicas::new(4, 2), &mut [0.0; 4], &mut [0.0; 2]);
}

/// An empty batch has no energies, and a model without variables has its offset.
#[test]
fn empty_batches_and_models() {
    let model = Model::from(&random_qubo(4, 50, 1));
    Cpu::new(&model).fields(&Replicas::new(4, 0), &mut [], &mut []);

    let empty = Model::from(&random_qubo(0, 50, 1));
    let mut energies = [0.0; 2];
    Cpu::new(&empty).fields(&Replicas::new(0, 2), &mut [], &mut energies);

    assert_eq!(energies, [17.0; 2]);
}
