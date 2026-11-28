//! The layout of a batch of replicas.

use tempering_qubo_arrayfire::Replicas;

/// Replicas are the columns of a column-major matrix of zeros and ones.
#[test]
fn replicas_are_columns() {
    let mut replicas = Replicas::from_bits(2, [&[true, false][..], &[false, false][..]]);
    replicas.set(1, &[false, true]);
    replicas.push(&[true, true]);

    assert_eq!(replicas.variables(), 2);
    assert_eq!(replicas.count(), 3);
    assert_eq!(replicas.values(), [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    assert_eq!(replicas.replica(2), [1.0, 1.0]);
}

/// An assignment of the wrong length is refused.
#[test]
#[should_panic(expected = "one value per variable")]
fn short_assignment_panics() {
    Replicas::new(3, 1).set(0, &[true]);
}

/// A replica past the end is refused.
#[test]
#[should_panic(expected = "replica 2 of 2")]
fn missing_replica_panics() {
    let _ = Replicas::new(3, 2).replica(2);
}
