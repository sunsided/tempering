//! Mesh refinement study of the manufactured heat problem.

use fem_validation::Path;
use fem_validation::heat::{SOLVER_TOLERANCE, observed_rate, study};

/// Grid intervals per side of the meshes in the study.
const LEVELS: [usize; 4] = [8, 16, 32, 64];

/// The L2 error converges at second order and the gradient error at first order, for both
/// operator paths.
#[test]
fn errors_converge_at_the_expected_rates() {
    for path in Path::ALL {
        let rows = study(&LEVELS, path).unwrap();

        for pair in rows.windows(2) {
            let (coarse, fine) = (pair[0], pair[1]);
            let l2_rate = observed_rate((coarse.h, coarse.l2_error), (fine.h, fine.l2_error));
            let gradient_rate = observed_rate(
                (coarse.h, coarse.gradient_error),
                (fine.h, fine.gradient_error),
            );

            assert!((1.9..2.1).contains(&l2_rate), "{path:?}: L2 rate {l2_rate}");
            assert!(
                (0.95..1.05).contains(&gradient_rate),
                "{path:?}: gradient rate {gradient_rate}"
            );
        }
    }
}

/// The conjugate gradient residual falls below the requested tolerance on every mesh.
#[test]
fn solver_residual_meets_the_tolerance() {
    for row in study(&LEVELS, Path::MatrixFree).unwrap() {
        assert!(row.relative_residual <= SOLVER_TOLERANCE, "{row:?}");
        assert!(row.iterations >= 1);
    }
}

/// The errors on the 16 x 16 mesh match the values recorded in the README, so that a change
/// in the discretization cannot go unnoticed.
#[test]
fn errors_match_the_recorded_table() {
    let row = study(&[16], Path::Assembled).unwrap()[0];

    assert!((row.l2_error - 4.8228e-3).abs() < 1e-6, "{row:?}");
    assert!((row.gradient_error - 2.0522e-1).abs() < 1e-4, "{row:?}");
    assert_eq!(row.nodes, 289);
}
