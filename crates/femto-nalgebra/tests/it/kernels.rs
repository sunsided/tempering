//! Element kernels computed by `femto-core` and checked with `nalgebra` arithmetic.

use femto_core::element::Tet4;
use femto_core::kernel::{diffusion, elasticity};
use femto_core::material::LinearIsotropic;
use femto_nalgebra::{
    block_matrix, blocks, matrix, nodal_values, nodal_vector, points, rows, vertices,
};
use nalgebra::{Point3, SMatrix, SVector, Vector3};

/// The corners of a tetrahedron without special symmetry.
const CORNERS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.1, 0.0],
    [0.2, 0.9, 0.1],
    [0.1, 0.2, 1.1],
];

/// A nodal displacement field without special structure.
const DISPLACEMENT: [[f64; 3]; 4] = [
    [0.01, -0.02, 0.03],
    [0.00, 0.04, -0.01],
    [-0.03, 0.02, 0.02],
    [0.02, 0.01, -0.04],
];

/// The flattened elastic stiffness times the flattened displacement is the internal force
/// the kernel computes directly.
#[test]
fn flattened_stiffness_reproduces_the_internal_force() {
    let cell = Tet4::new(CORNERS).unwrap();
    let material = LinearIsotropic::from_young_poisson(2.0, 0.3).unwrap();
    let mut local = [[[[0.0; 3]; 3]; 4]; 4];
    let mut force = [[0.0; 3]; 4];

    elasticity::stiffness(&cell, &material, &mut local);
    elasticity::internal_force(&cell, &material, &DISPLACEMENT, &mut force);
    let stiffness: SMatrix<f64, 12, 12> = block_matrix(&local);
    let product = stiffness * nodal_vector::<_, 3, 4, 12>(&DISPLACEMENT);

    assert!((product - nodal_vector::<_, 3, 4, 12>(&force)).amax() < 1e-15);
    assert!((stiffness - stiffness.transpose()).amax() < 1e-15);
}

/// Rigid translations and infinitesimal rotations span the null space of the stiffness.
#[test]
fn rigid_body_modes_carry_no_force() {
    let cell = Tet4::new(CORNERS).unwrap();
    let material = LinearIsotropic::from_young_poisson(2.0, 0.3).unwrap();
    let mut local = [[[[0.0; 3]; 3]; 4]; 4];
    elasticity::stiffness(&cell, &material, &mut local);
    let stiffness: SMatrix<f64, 12, 12> = block_matrix(&local);
    let corners: [Point3<f64>; 4] = points(&CORNERS);

    for axis in [Vector3::x(), Vector3::y(), Vector3::z()] {
        let translation = corners.map(|_| axis.into());
        let rotation = corners.map(|corner| axis.cross(&corner.coords).into());

        for mode in [translation, rotation] {
            let flat: SVector<f64, 12> = nodal_vector(&mode);

            assert!((stiffness * flat).amax() < 1e-14);
        }
    }
}

/// The scalar stiffness converts as a plain matrix: symmetric with vanishing row sums.
#[test]
fn diffusion_stiffness_annihilates_constants() {
    let cell = Tet4::new(CORNERS).unwrap();
    let mut local = [[0.0; 4]; 4];
    diffusion::stiffness(&cell, 1.5, &mut local);

    let stiffness = matrix(&local);

    assert!((stiffness * SVector::<f64, 4>::repeat(1.0)).amax() < 1e-15);
    assert!((stiffness - stiffness.transpose()).amax() < 1e-15);
    assert!(stiffness.trace() > 0.0);
}

/// Every conversion is undone by its inverse.
#[test]
fn conversions_round_trip() {
    let table = [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let flat =
        SMatrix::<f64, 6, 6>::from_fn(|row, col| f64::from(u8::try_from(row * 6 + col).unwrap()));
    let local: [[[[f64; 3]; 3]; 2]; 2] = blocks(&flat);
    let values: [[f64; 3]; 4] = nodal_values(&nodal_vector::<_, 3, 4, 12>(&DISPLACEMENT));

    assert_eq!(rows(&matrix(&table)), table);
    assert_eq!(matrix(&table)[(0, 2)], 3.0);
    assert_eq!(block_matrix::<_, 3, 2, 6>(&local), flat);
    assert_eq!(values, DISPLACEMENT);
    assert_eq!(vertices(&points(&CORNERS)), CORNERS);
}

/// A dense copy of an assembled matrix has the entries of the sparse one.
#[cfg(feature = "alloc")]
#[test]
fn dense_copy_matches_the_sparse_matrix() {
    use femto_nalgebra::dense::dense;
    use femto_solve::CsrView;

    let matrix = CsrView::new(&[0_u16, 1, 3], &[1, 0, 1], &[2.0_f32, -1.0, 4.0]).unwrap();

    let copy = dense(&matrix);

    assert_eq!(
        copy,
        nalgebra::DMatrix::from_row_slice(2, 2, &[0.0, 2.0, -1.0, 4.0])
    );
}
