//! Fuzzes the element constructors and kernels with degenerate and extreme simplices.
//!
//! A sliver, a collapsed cell, coordinates at the edge of the float range or NaN must be
//! reported as [`Error::DegenerateElement`]. A cell that is accepted must have a finite,
//! positive measure and finite gradients, because every kernel divides and multiplies by
//! them without looking again.
//!
//! [`Error::DegenerateElement`]: femto_core::Error::DegenerateElement

#![no_main]

use arbitrary::Arbitrary;
use femto_core::Scalar;
use femto_core::element::{LinearSimplex, Orientation, Tet4, Tri3};
use femto_core::kernel::{diffusion, elasticity, mass};
use femto_core::material::LinearIsotropic;
use libfuzzer_sys::fuzz_target;

/// One fuzz case: a triangle and a tetrahedron in both precisions, and a material.
#[derive(Debug, Arbitrary)]
struct Input {
    /// Vertices of the double-precision triangle.
    triangle: [[f64; 2]; 3],
    /// Vertices of the single-precision triangle.
    triangle_single: [[f32; 2]; 3],
    /// Vertices of the double-precision tetrahedron.
    tetrahedron: [[f64; 3]; 4],
    /// Vertices of the single-precision tetrahedron.
    tetrahedron_single: [[f32; 3]; 4],
    /// Young's modulus; any float.
    young: f64,
    /// Poisson's ratio; any float.
    poisson: f64,
}

/// Checks an accepted cell and runs every kernel on it.
fn exercise<S, C, const D: usize, const N: usize>(cell: &C, material: Option<LinearIsotropic<S>>)
where
    S: Scalar,
    C: LinearSimplex<S, D, N>,
{
    assert!(cell.measure().is_finite() && cell.measure() > S::ZERO);
    assert!(
        cell.gradients()
            .iter()
            .flatten()
            .all(|entry| entry.is_finite())
    );
    assert!(matches!(
        cell.orientation(),
        Orientation::Positive | Orientation::Negative
    ));

    let mut scalar = [[S::ZERO; N]; N];
    diffusion::stiffness(cell, S::ONE, &mut scalar);
    mass::consistent::<S, C, D, D, N>(cell, S::ONE, &mut scalar);

    if let Some(material) = material {
        let mut blocks = [[[[S::ZERO; D]; D]; N]; N];
        elasticity::stiffness(cell, &material, &mut blocks);
    }
}

/// Converts a material to single precision, if it is still valid there.
fn single(material: Option<LinearIsotropic<f64>>) -> Option<LinearIsotropic<f32>> {
    let material = material?;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "a rounded parameter is validated again by the constructor"
    )]
    LinearIsotropic::from_lame(material.lambda() as f32, material.mu() as f32).ok()
}

fuzz_target!(|input: Input| {
    let material = LinearIsotropic::from_young_poisson(input.young, input.poisson).ok();

    if let Some(material) = material {
        assert!(material.mu() > 0.0 && material.mu().is_finite());
        assert!(material.lambda().is_finite() && material.lambda() + material.mu() > 0.0);
    }

    if let Ok(cell) = Tri3::new(input.triangle) {
        exercise(&cell, material);
    }

    if let Ok(cell) = Tri3::new(input.triangle_single) {
        exercise(&cell, single(material));
    }

    if let Ok(cell) = Tet4::new(input.tetrahedron) {
        exercise(&cell, material);
    }

    if let Ok(cell) = Tet4::new(input.tetrahedron_single) {
        exercise(&cell, single(material));
    }
});
