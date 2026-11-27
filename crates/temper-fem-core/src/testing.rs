//! Helpers shared by the unit tests of this crate.

/// Asserts that two numbers differ by at most `tolerance`.
///
/// # Panics
///
/// Panics with both values if they are further apart or either is NaN.
#[track_caller]
pub(crate) fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    let distance = (actual - expected).abs();

    assert!(
        distance <= tolerance,
        "{actual} differs from {expected} by {distance}, more than {tolerance}"
    );
}

/// Asserts that two equally long sequences agree entry by entry within `tolerance`.
///
/// # Panics
///
/// Panics if the lengths differ or any pair of entries is further apart.
#[track_caller]
pub(crate) fn assert_all_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());

    for (&left, &right) in actual.iter().zip(expected) {
        assert_close(left, right, tolerance);
    }
}
