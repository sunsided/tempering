//! Round trips of the `serde` representations through a binary format without allocation.

use serde::Serialize;
use serde::de::DeserializeOwned;
use tempering_core::{Budget, Error, Progress, StopReason, Work};

/// Serializes `value` with postcard into a stack buffer and reads it back.
fn round_trip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    let mut buffer = [0_u8; 64];
    let bytes = postcard::to_slice(value, &mut buffer).expect("64 bytes hold every value here");

    postcard::from_bytes(bytes).expect("a value written by postcard reads back")
}

#[test]
fn budgets_round_trip() {
    for budget in [
        Budget::Steps(7),
        Budget::Evaluations(0),
        Budget::WorkUnits(u64::MAX),
    ] {
        assert_eq!(round_trip(&budget), budget);
    }
}

#[test]
fn a_progress_report_round_trips() {
    let progress = Progress::new(Work::new(3, 4, 5), StopReason::BudgetExhausted);

    assert_eq!(round_trip(&progress), progress);
}

#[test]
fn errors_round_trip() {
    let errors = [
        Error::WorkspaceTooSmall {
            required: 12,
            provided: 3,
        },
        Error::BudgetExceeded,
        Error::InvalidParameter,
    ];

    for error in errors {
        assert_eq!(round_trip(&error), error);
    }
}

#[test]
fn a_partly_spent_budget_resumes_with_what_is_left() {
    let mut budget = Budget::WorkUnits(10);
    budget
        .charge(Work::new(1, 1, 4))
        .expect("4 of 10 units fit");

    let mut restored = round_trip(&budget);

    assert_eq!(restored.remaining(), 6);
    assert!(restored.charge(Work::new(1, 1, 7)).is_err());
}
