//! Constant-strain patch tests on distorted meshes, through both operator paths.

use fem_validation::Path;
use fem_validation::grid::Mesh;
use fem_validation::patch::{
    Tension, curved_tetrahedron_patch, displacement_patch, hexahedron_patch,
    quadratic_tetrahedron_patch, quadratic_triangle_patch, quadrilateral_patch, serendipity_patch,
    tetrahedron_patch, traction_patch, triangle_patch,
};
use femto_core::element::ElementNodes;
use femto_core::material::LinearIsotropic;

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

/// A planar displacement gradient with stretch, shear and rotation.
const PLANAR_GRADIENT: [[f64; 2]; 2] = [[2e-3, -1e-3], [4e-3, 3e-3]];

/// A spatial displacement gradient with stretch, shear and rotation.
const SPATIAL_GRADIENT: [[f64; 3]; 3] =
    [[2e-3, -1e-3, 5e-4], [4e-3, 3e-3, -2e-3], [1e-3, 0.0, -4e-3]];

/// Runs the displacement patch test on a planar mesh through both paths and asserts that
/// it passes to rounding error.
fn assert_planar_patch<const N: usize>(mesh: &Mesh<2, N>)
where
    [[f64; 2]; N]: ElementNodes<f64, 2, N>,
{
    let material = LinearIsotropic::plane_stress(YOUNG, POISSON).unwrap();

    for path in Path::ALL {
        let result =
            displacement_patch(mesh, &material, &PLANAR_GRADIENT, &[0.1, -0.2], path).unwrap();

        assert!(
            result.displacement_error < 1e-12,
            "N = {N}, {path:?}: {result:?}"
        );
        assert!(result.stress_error < 1e-9, "N = {N}, {path:?}: {result:?}");
    }
}

/// Runs the displacement patch test on a spatial mesh through both paths.
fn assert_spatial_patch<const N: usize>(mesh: &Mesh<3, N>)
where
    [[f64; 3]; N]: ElementNodes<f64, 3, N>,
{
    let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();

    for path in Path::ALL {
        let result =
            displacement_patch(mesh, &material, &SPATIAL_GRADIENT, &[0.1, -0.2, 0.3], path)
                .unwrap();

        assert!(
            result.displacement_error < 1e-12,
            "N = {N}, {path:?}: {result:?}"
        );
        assert!(result.stress_error < 1e-9, "N = {N}, {path:?}: {result:?}");
    }
}

/// Distorted bilinear quadrilaterals pass the patch test.
#[test]
fn quadrilaterals_pass_the_displacement_patch_test() {
    assert_planar_patch(&quadrilateral_patch());
}

/// Quadratic triangles with curved interior edges pass the patch test.
#[test]
fn quadratic_triangles_pass_the_displacement_patch_test() {
    assert_planar_patch(&quadratic_triangle_patch());
}

/// Serendipity quadrilaterals with curved interior edges pass the patch test.
#[test]
fn serendipity_quadrilaterals_pass_the_displacement_patch_test() {
    assert_planar_patch(&serendipity_patch());
}

/// Distorted trilinear hexahedra pass the patch test.
#[test]
fn hexahedra_pass_the_displacement_patch_test() {
    assert_spatial_patch(&hexahedron_patch());
}

/// Straight-sided quadratic tetrahedra on a distorted mesh pass the patch test.
#[test]
fn quadratic_tetrahedra_pass_the_displacement_patch_test() {
    assert_spatial_patch(&quadratic_tetrahedron_patch());
}

/// Curved quadratic tetrahedra pass it to the accuracy of the four-point rule: the error
/// is small but clearly above rounding, which documents the limit.
#[test]
fn curved_quadratic_tetrahedra_pass_to_quadrature_accuracy() {
    let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();
    let result = displacement_patch(
        &curved_tetrahedron_patch(),
        &material,
        &SPATIAL_GRADIENT,
        &[0.1, -0.2, 0.3],
        Path::Assembled,
    )
    .unwrap();

    assert!(result.displacement_error < 1e-6, "{result:?}");
    assert!(result.displacement_error > 1e-10, "{result:?}");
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
