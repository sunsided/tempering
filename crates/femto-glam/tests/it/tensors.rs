//! Row-major tensors and column-major `glam` matrices describe the same linear map.

use femto_core::material::LinearIsotropic;
use femto_glam::RowMajor;
use glam::{DMat2, DMat3, DVec3, Mat2, Mat3, Vec2, Vec3};

/// A 3 x 3 tensor without symmetry.
const TENSOR: [[f64; 3]; 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];

/// The same tensor in single precision.
const SINGLE: [[f32; 3]; 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];

/// Entry `(row, column)` of the array is entry `(row, column)` of the matrix.
#[test]
fn entries_keep_their_row_and_column() {
    let matrix = DMat3::from_row_arrays(&TENSOR);
    let small = Mat2::from_row_arrays(&[[1.0, 2.0], [3.0, 4.0]]);

    assert_eq!(matrix.row(1), DVec3::new(4.0, 5.0, 6.0));
    assert_eq!(matrix.col(2), DVec3::new(3.0, 6.0, 10.0));
    assert_eq!(matrix * DVec3::X, DVec3::new(1.0, 4.0, 7.0));
    assert_eq!(small * Vec2::Y, Vec2::new(2.0, 4.0));
}

/// The conversion is undone by its inverse in every supported type.
#[test]
fn conversions_round_trip() {
    assert_eq!(DMat3::from_row_arrays(&TENSOR).to_row_arrays(), TENSOR);
    assert_eq!(Mat3::from_row_arrays(&SINGLE).to_row_arrays(), SINGLE);
    assert_eq!(
        DMat2::from_row_arrays(&[[1.0, 2.0], [3.0, 4.0]]).to_row_arrays(),
        [[1.0, 2.0], [3.0, 4.0]]
    );
    assert_eq!(Mat2::IDENTITY.to_row_arrays(), [[1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(
        Mat3::from_row_arrays(&SINGLE) * Vec3::Z,
        Vec3::new(3.0, 6.0, 10.0)
    );
}

/// Linear isotropic stress is frame-indifferent: rotating the strain rotates the stress.
#[test]
fn stress_rotates_with_the_strain() {
    let material = LinearIsotropic::from_young_poisson(3.0, 0.25).unwrap();
    let strain = [[0.02, 0.01, 0.0], [0.01, -0.01, 0.005], [0.0, 0.005, 0.03]];
    let rotation = DMat3::from_axis_angle(DVec3::new(1.0, 2.0, 2.0) / 3.0, 0.7);
    let rotate = |tensor: &[[f64; 3]; 3]| {
        (rotation * DMat3::from_row_arrays(tensor) * rotation.transpose()).to_row_arrays()
    };

    let rotated_stress = rotate(&material.stress(&strain));
    let stress_of_rotated = material.stress(&rotate(&strain));

    for (left, right) in rotated_stress
        .iter()
        .flatten()
        .zip(stress_of_rotated.iter().flatten())
    {
        assert!((left - right).abs() < 1e-15);
    }
}
