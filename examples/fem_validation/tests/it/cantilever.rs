//! The cantilever beam against beam theory.

use fem_validation::Path;
use fem_validation::cantilever::{Beam, row, solve};

/// Beam theory itself: the Timoshenko deflection exceeds Euler-Bernoulli by the shear term.
#[test]
fn reference_values_follow_beam_theory() {
    let beam = Beam::SLENDER;

    assert!((beam.euler_bernoulli() - 2.048).abs() < 1e-12);
    assert!((beam.timoshenko() - 2.072_96).abs() < 1e-12);
}

/// Under refinement the tip deflection rises monotonically toward the Timoshenko value,
/// the remaining gap shrinks by more than a factor of 2.5 per refinement, and the finest
/// mesh is within 1.5 percent.
#[test]
fn tip_deflection_converges_to_beam_theory() {
    let beam = Beam::SLENDER;
    let ratios: Vec<f64> = [2, 4, 8, 16]
        .into_iter()
        .map(|ny| row(&beam, ny, Path::Assembled).unwrap().ratio)
        .collect();

    for pair in ratios.windows(2) {
        assert!(
            pair[0] < pair[1],
            "deflection must grow under refinement: {ratios:?}"
        );
        assert!(
            (1.0 - pair[0]) > 2.5 * (1.0 - pair[1]),
            "gap must shrink: {ratios:?}"
        );
    }

    assert!((0.985..1.0).contains(&ratios[3]), "{ratios:?}");
}

/// The loaded beam is in equilibrium with its support: the clamped end bends down
/// nowhere, and the whole end face moves down.
#[test]
fn displacement_field_is_plausible() {
    let (mesh, solution) = solve(&Beam::SLENDER, 4, Path::MatrixFree).unwrap();

    for (node, displacement) in mesh.nodes.iter().zip(solution.values.chunks_exact(2)) {
        if node[0].abs() < 1e-12 {
            assert!(displacement.iter().all(|component| component.abs() < 1e-15));
        } else {
            assert!(displacement[1] < 0.0, "node {node:?} moved up");
        }
    }
}

/// Odd and zero cell counts through the height are rejected.
#[test]
fn invalid_resolution_is_rejected() {
    assert!(solve(&Beam::SLENDER, 3, Path::Assembled).is_err());
    assert!(solve(&Beam::SLENDER, 0, Path::Assembled).is_err());
}
