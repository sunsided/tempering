//! Tests of the uncertain-loads example.

use uncertain_loads::enclosure::{
    bound_linear, bound_linear_from_box, bound_linear_split, interval_box, sparse_polynomial,
};
use uncertain_loads::{Cantilever, Case, Uncertainty};

/// Factors at which the tests sample: the corners and points in between.
const FACTORS: [f64; 4] = [-1.0, -0.3, 0.4, 1.0];

/// The weights of `w_tip - w_mid`.
const RELATIVE: [f64; 2] = [-1.0, 1.0];

/// Superposing the two unit responses reproduces a full solve of a combined case.
#[test]
fn superposition_matches_a_full_solve() {
    let model = Cantilever::new().unwrap();
    let case = Case {
        modulus: 950.0,
        end: 1.1,
        mid: 0.7,
    };
    let solved = model.solve(&case).unwrap();
    let superposed = model.superpose(&case);

    for (solved, superposed) in solved.iter().zip(superposed) {
        assert!((solved - superposed).abs() <= 1e-9 * solved.abs());
    }
}

/// The polynomial zonotope is exact: evaluated at the factors of a case it gives the
/// superposed readings of that case.
#[test]
fn the_polynomial_zonotope_is_exact() {
    let model = Cantilever::new().unwrap();
    let uncertainty = Uncertainty::NOMINAL;
    let set = sparse_polynomial(&model, &uncertainty);

    for alpha in FACTORS {
        for beta in FACTORS {
            for gamma in FACTORS {
                let point = set.evaluate(&[alpha, beta, gamma], &[]);
                let expected = model.superpose(&uncertainty.case(alpha, beta, gamma));

                for sensor in 0..2 {
                    assert!((point[sensor] - expected[sensor]).abs() <= 1e-12 * expected[1]);
                }
            }
        }
    }
}

/// Full solves at sampled cases lie inside every bound, and the bounds nest: the box is the
/// loosest, splitting tightens the polynomial zonotope's.
#[test]
fn sampled_solves_respect_every_bound() {
    let model = Cantilever::new().unwrap();
    let uncertainty = Uncertainty::NOMINAL;
    let set = sparse_polynomial(&model, &uncertainty);
    let from_box = bound_linear_from_box(&interval_box(&model, &uncertainty), RELATIVE);
    let from_set = bound_linear(&set, RELATIVE);
    let refined = bound_linear_split(&set, RELATIVE, 2);

    for alpha in [-1.0, 1.0] {
        for beta in [-1.0, 1.0] {
            for gamma in FACTORS {
                let [mid, tip] = model.solve(&uncertainty.case(alpha, beta, gamma)).unwrap();
                let relative = tip - mid;
                let slack = 1e-9 * relative;

                assert!(refined.lo - slack <= relative && relative <= refined.hi + slack);
            }
        }
    }

    let rounding = 1e-12 * from_box.hi;

    assert!(from_box.lo <= from_set.lo && from_set.lo <= refined.lo + rounding);
    assert!(refined.hi <= from_set.hi + rounding && from_set.hi <= from_box.hi);
    assert!(refined.width() < 0.6 * from_box.width());
}

/// The upper bound is attained by the softest beam under both largest loads.
#[test]
fn the_upper_bound_is_attained() {
    let model = Cantilever::new().unwrap();
    let uncertainty = Uncertainty::NOMINAL;
    let set = sparse_polynomial(&model, &uncertainty);
    let bound = bound_linear(&set, RELATIVE);
    let [mid, tip] = model.solve(&uncertainty.case(1.0, 1.0, 1.0)).unwrap();

    assert!((tip - mid - bound.hi).abs() <= 1e-9 * bound.hi);
}
