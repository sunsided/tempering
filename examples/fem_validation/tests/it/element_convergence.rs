//! Convergence orders of every element on the manufactured heat problem.
//!
//! Linear elements converge at `h^2` in the L2 norm and `h^1` in the gradient; quadratic
//! elements one order higher. The asserted windows are those orders within a few tenths,
//! measured between the two finest meshes of each study.

use fem_validation::Path;
use fem_validation::grid::{
    Mesh, hexahedra, interval, quadratic_lines, quadratic_tetrahedra, quadratic_triangles,
    quadrilaterals, rectangle, serendipity_quadrilaterals, unit_cube,
};
use fem_validation::heat::{ErrorRule, Row, observed_rate, study_on};
use femto_core::element::ElementNodes;

/// Runs the study and returns the observed L2 and gradient rates between the two finest
/// meshes.
fn rates<const D: usize, const N: usize>(
    levels: &[usize],
    path: Path,
    mesh: impl Fn(usize) -> Mesh<D, N>,
) -> (f64, f64, Row)
where
    [[f64; D]; N]: ElementNodes<f64, D, N> + ErrorRule<D>,
{
    let rows = study_on(levels, path, mesh).unwrap();
    let (coarse, fine) = (rows[rows.len() - 2], rows[rows.len() - 1]);

    (
        observed_rate((coarse.h, coarse.l2_error), (fine.h, fine.l2_error)),
        observed_rate(
            (coarse.h, coarse.gradient_error),
            (fine.h, fine.gradient_error),
        ),
        fine,
    )
}

/// Asserts that the observed rates are within `0.2` below and `0.3` above the expected
/// orders `degree + 1` and `degree`.
#[track_caller]
fn assert_rates((l2, gradient, row): (f64, f64, Row), degree: f64) {
    assert!(
        (degree + 0.8..degree + 1.3).contains(&l2),
        "L2 rate {l2} for degree {degree}: {row:?}"
    );
    assert!(
        (degree - 0.2..degree + 0.3).contains(&gradient),
        "gradient rate {gradient} for degree {degree}: {row:?}"
    );
}

/// Two- and three-node lines on the unit interval.
#[test]
fn lines_converge() {
    assert_rates(rates(&[8, 16], Path::Assembled, interval), 1.0);
    assert_rates(
        rates(&[4, 8], Path::MatrixFree, |n| quadratic_lines(&interval(n))),
        2.0,
    );
}

/// Bilinear and serendipity quadrilaterals.
#[test]
fn quadrilaterals_converge() {
    let quads = |n| quadrilaterals(n, n, 1.0, 1.0);

    assert_rates(rates(&[8, 16], Path::Assembled, quads), 1.0);
    assert_rates(rates(&[8, 16], Path::MatrixFree, quads), 1.0);
    assert_rates(
        rates(&[4, 8], Path::Assembled, |n| {
            serendipity_quadrilaterals(&quads(n))
        }),
        2.0,
    );
}

/// Quadratic triangles.
#[test]
fn quadratic_triangles_converge() {
    let mesh = |n| quadratic_triangles(&rectangle(n, n, 1.0, 1.0));

    assert_rates(rates(&[4, 8], Path::Assembled, mesh), 2.0);
    assert_rates(rates(&[4, 8], Path::MatrixFree, mesh), 2.0);
}

/// Linear and quadratic tetrahedra, and trilinear hexahedra, in three dimensions.
#[test]
fn volume_elements_converge() {
    assert_rates(rates(&[4, 8], Path::Assembled, unit_cube), 1.0);
    assert_rates(rates(&[4, 8], Path::MatrixFree, hexahedra), 1.0);
    assert_rates(
        rates(&[4, 8], Path::Assembled, |n| {
            quadratic_tetrahedra(&unit_cube(n))
        }),
        2.0,
    );
}
