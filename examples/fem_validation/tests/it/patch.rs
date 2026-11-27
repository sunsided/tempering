//! Constant-strain patch tests on distorted meshes, through both operator paths.

use fem_validation::Path;
use fem_validation::patch::{
    Tension, displacement_patch, tetrahedron_patch, traction_patch, triangle_patch,
};
use temper_fem_core::material::LinearIsotropic;

/// Young's modulus of the patch material.
const YOUNG: f64 = 1000.0;
/// Poisson's ratio of the patch material.
const POISSON: f64 = 0.3;

/// A prescribed linear displacement on the boundary of a distorted triangle mesh is
/// reproduced at the interior nodes, with constant stress, to rounding error.
#[test]
fn triangles_pass_the_displacement_patch_test() {
    let material = LinearIsotropic::plane_stress(YOUNG, POISSON).unwrap();
    let gradient = [[2e-3, -1e-3], [4e-3, 3e-3]];

    for path in Path::ALL {
        let result =
            displacement_patch(&triangle_patch(), &material, &gradient, &[0.1, -0.2], path)
                .unwrap();

        assert!(result.displacement_error < 1e-12, "{path:?}: {result:?}");
        assert!(result.stress_error < 1e-9, "{path:?}: {result:?}");
    }
}

/// The same in three dimensions, on distorted tetrahedra.
#[test]
fn tetrahedra_pass_the_displacement_patch_test() {
    let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();
    let gradient = [[2e-3, -1e-3, 5e-4], [4e-3, 3e-3, -2e-3], [1e-3, 0.0, -4e-3]];

    for path in Path::ALL {
        let result = displacement_patch(
            &tetrahedron_patch(),
            &material,
            &gradient,
            &[0.1, -0.2, 0.3],
            path,
        )
        .unwrap();

        assert!(result.displacement_error < 1e-12, "{path:?}: {result:?}");
        assert!(result.stress_error < 1e-9, "{path:?}: {result:?}");
    }
}

/// The patch test is not vacuous: the distorted meshes really are irregular, and the
/// interior nodes really are unknowns.
#[test]
fn patch_meshes_are_irregular() {
    let mesh = triangle_patch();
    let off_grid = mesh
        .nodes
        .iter()
        .filter(|node| {
            node.iter()
                .any(|c| (c * 4.0 - (c * 4.0).round()).abs() > 1e-3)
        })
        .count();

    assert_eq!(off_grid, 9);
    assert!(mesh.view().measure().unwrap() > 0.999_999);
}

/// A uniaxial traction applied as a Neumann load gives the uniaxial stress state and the
/// displacements of Hooke's law, including the Poisson contraction.
#[test]
fn triangles_pass_the_traction_patch_test() {
    let tension = Tension {
        young: YOUNG,
        poisson: POISSON,
        stress: 10.0,
    };

    for path in Path::ALL {
        let result = traction_patch(tension, path).unwrap();

        assert!(result.displacement_error < 1e-11, "{path:?}: {result:?}");
        assert!(result.stress_error < 1e-8, "{path:?}: {result:?}");
        assert!(result.iterations > 1, "the solve was not trivial");
    }
}
