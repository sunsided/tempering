//! Hyperelastic materials for large deformations.
//!
//! A hyperelastic material is an energy density `Psi(F)` of the deformation gradient `F`.
//! Its first derivative is the first Piola-Kirchhoff stress `P`, which gives nodal forces;
//! its second derivative, applied to a direction `dF`, gives the Jacobian action a Newton
//! solver needs. Materials implement all three consistently, and the tests check each
//! against finite differences of the one before.
//!
//! | Material | Use | Inverted elements |
//! |---|---|---|
//! | [`Corotational`] | cheap, exact for rigid rotations, linear in the stretch | rejected with an error |
//! | [`StableNeoHookean`] | soft bodies with strong volume preservation | handled: energy stays finite and pushes back |
//! | [`SaintVenantKirchhoff`] | large rotations, moderate strains, thin structures | evaluated, but offers no resistance against collapse |
//!
//! All three are parameterized by the Lamé parameters of
//! [`LinearIsotropic`](crate::material::LinearIsotropic) and agree with linear
//! elasticity for small strains.

mod corotational;
mod neo_hookean;
mod saint_venant;

pub use corotational::Corotational;
pub use neo_hookean::StableNeoHookean;
pub use saint_venant::SaintVenantKirchhoff;

use crate::{Error, Scalar};

use crate::dynamics::tensor::Mat3;

/// An isotropic hyperelastic energy density and its first two derivatives.
pub trait Hyperelastic<S: Scalar> {
    /// Returns the strain energy per unit rest volume. Zero for the undeformed state and
    /// for any rigid rotation of it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the material cannot evaluate `f`.
    fn energy_density(&self, f: &Mat3<S>) -> Result<S, Error>;

    /// Returns the first Piola-Kirchhoff stress, the derivative of the energy density with
    /// respect to `f`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the material cannot evaluate `f`.
    fn first_piola(&self, f: &Mat3<S>) -> Result<Mat3<S>, Error>;

    /// Returns the change of the first Piola-Kirchhoff stress for a change `df` of the
    /// deformation gradient: the second derivative of the energy density applied to `df`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedElement`] if the material cannot evaluate `f`.
    fn first_piola_differential(&self, f: &Mat3<S>, df: &Mat3<S>) -> Result<Mat3<S>, Error>;
}

impl<S: Scalar, M: Hyperelastic<S> + ?Sized> Hyperelastic<S> for &M {
    fn energy_density(&self, f: &Mat3<S>) -> Result<S, Error> {
        (**self).energy_density(f)
    }

    fn first_piola(&self, f: &Mat3<S>) -> Result<Mat3<S>, Error> {
        (**self).first_piola(f)
    }

    fn first_piola_differential(&self, f: &Mat3<S>, df: &Mat3<S>) -> Result<Mat3<S>, Error> {
        (**self).first_piola_differential(f, df)
    }
}

#[cfg(test)]
mod tests {
    use crate::Error;
    use crate::material::LinearIsotropic;

    use super::{Corotational, Hyperelastic, SaintVenantKirchhoff, StableNeoHookean};
    use crate::dynamics::tensor::{self, Mat3};
    use crate::dynamics::testing::{assert_tensor_close, rotation};

    /// A deformation gradient with stretch, shear and a large rotation.
    fn deformation() -> Mat3<f64> {
        let stretch = [[1.3, 0.2, -0.1], [0.1, 0.8, 0.3], [0.0, -0.2, 1.1]];

        tensor::mul(&rotation([1.0, 2.0, -0.5], 1.9), &stretch)
    }

    /// A direction without special structure.
    const DIRECTION: Mat3<f64> = [[0.3, -0.7, 0.2], [0.5, 0.1, -0.4], [-0.6, 0.8, 0.9]];

    /// The linear material both nonlinear ones are derived from.
    fn linear() -> LinearIsotropic<f64> {
        LinearIsotropic::from_young_poisson(100.0, 0.35).unwrap()
    }

    /// Returns the central finite difference of `function` at `f` along `df`.
    fn difference<T>(
        f: &Mat3<f64>,
        df: &Mat3<f64>,
        function: impl Fn(&Mat3<f64>) -> T,
        combine: impl Fn(T, T, f64) -> T,
    ) -> T {
        let step = 1e-6;
        let forward = function(&tensor::add_scaled(f, step, df));
        let backward = function(&tensor::add_scaled(f, -step, df));

        combine(forward, backward, 0.5 / step)
    }

    /// Asserts the properties every hyperelastic material of this crate must have.
    fn assert_consistent(material: &impl Hyperelastic<f64>) {
        let f = deformation();
        let stress = material.first_piola(&f).unwrap();

        assert_rest_state_is_stress_free(material);
        assert_stress_is_the_energy_gradient(material, &f, &stress);
        assert_differential_is_the_stress_derivative(material, &f);
        assert_frame_indifferent(material, &f, &stress);
        assert_linearizes_to_hooke(material);
    }

    /// Energy and stress vanish at the identity and at a pure rotation.
    fn assert_rest_state_is_stress_free(material: &impl Hyperelastic<f64>) {
        for f in [tensor::identity(), rotation([0.2, 0.9, 0.4], 2.8)] {
            assert!(material.energy_density(&f).unwrap().abs() < 1e-12);
            assert_tensor_close(&material.first_piola(&f).unwrap(), &[[0.0; 3]; 3], 1e-11);
        }
    }

    /// The stress contracted with a direction is the directional derivative of the energy.
    fn assert_stress_is_the_energy_gradient(
        material: &impl Hyperelastic<f64>,
        f: &Mat3<f64>,
        stress: &Mat3<f64>,
    ) {
        let slope = difference(
            f,
            &DIRECTION,
            |g| material.energy_density(g).unwrap(),
            |a, b, scale| (a - b) * scale,
        );

        assert!(
            (tensor::double_dot(stress, &DIRECTION) - slope).abs() < 1e-6 * slope.abs().max(1.0)
        );
    }

    /// The differential is the directional derivative of the stress, and it is symmetric.
    fn assert_differential_is_the_stress_derivative(
        material: &impl Hyperelastic<f64>,
        f: &Mat3<f64>,
    ) {
        let other = tensor::transpose(&DIRECTION);
        let differential = material.first_piola_differential(f, &DIRECTION).unwrap();
        let reference = difference(
            f,
            &DIRECTION,
            |g| material.first_piola(g).unwrap(),
            |a, b, scale| tensor::scale(&tensor::add_scaled(&a, -1.0, &b), scale),
        );
        let swapped = material.first_piola_differential(f, &other).unwrap();

        assert_tensor_close(&differential, &reference, 1e-5);
        assert!(
            (tensor::double_dot(&differential, &other) - tensor::double_dot(&swapped, &DIRECTION))
                .abs()
                < 1e-9
        );
    }

    /// Rotating the deformed state leaves the energy alone and rotates the stress.
    fn assert_frame_indifferent(
        material: &impl Hyperelastic<f64>,
        f: &Mat3<f64>,
        stress: &Mat3<f64>,
    ) {
        let turn = rotation([-0.4, 0.3, 0.7], 1.1);
        let turned = tensor::mul(&turn, f);

        let energy = material.energy_density(f).unwrap();
        assert!(energy > 0.0);
        assert!((material.energy_density(&turned).unwrap() - energy).abs() < 1e-10 * energy);
        assert_tensor_close(
            &material.first_piola(&turned).unwrap(),
            &tensor::mul(&turn, stress),
            1e-9,
        );
    }

    /// At the identity the tangent is Hooke's law with the Lamé parameters of `linear()`.
    fn assert_linearizes_to_hooke(material: &impl Hyperelastic<f64>) {
        let differential = material
            .first_piola_differential(&tensor::identity(), &DIRECTION)
            .unwrap();
        let strain = crate::material::small_strain(&DIRECTION);

        assert_tensor_close(&differential, &linear().stress(&strain), 1e-10);
    }

    /// The corotational material is consistent and frame indifferent.
    #[test]
    fn corotational_is_consistent() {
        assert_consistent(&Corotational::new(&linear()));
    }

    /// The stable Neo-Hookean material is consistent and frame indifferent.
    #[test]
    fn stable_neo_hookean_is_consistent() {
        assert_consistent(&StableNeoHookean::new(&linear()).unwrap());
    }

    /// The St. Venant–Kirchhoff material is consistent and frame indifferent.
    #[test]
    fn saint_venant_kirchhoff_is_consistent() {
        assert_consistent(&SaintVenantKirchhoff::new(&linear()));
    }

    /// Under uniaxial compression the St. Venant–Kirchhoff resisting stress peaks at a
    /// stretch of `1 / sqrt(3)` and vanishes at full collapse, where the energy stays
    /// finite: the documented weakness.
    #[test]
    fn saint_venant_kirchhoff_softens_under_compression() {
        let material = SaintVenantKirchhoff::new(&linear());
        let squeeze = |stretch: f64| [[stretch, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let resistance = |stretch: f64| -material.first_piola(&squeeze(stretch)).unwrap()[0][0];
        let peak = resistance(1.0 / 3.0_f64.sqrt());

        assert!(peak > resistance(0.7) && peak > resistance(0.4));
        assert!(resistance(0.0).abs() < 1e-12);
        assert!(material.energy_density(&squeeze(0.0)).unwrap().is_finite());
        assert!(
            (material.energy_density(&squeeze(-1.0)).unwrap()).abs() < 1e-12,
            "a mirrored element costs no energy"
        );
    }

    /// The corotational material rejects an inverted element; the stable Neo-Hookean one
    /// evaluates it, with a finite energy above that of the rest state and a stress that
    /// is consistent with it.
    #[test]
    fn inversion_is_rejected_or_survived() {
        let inverted = [[-0.6, 0.1, 0.0], [0.0, 1.1, 0.2], [0.1, 0.0, 0.9]];
        let corotational = Corotational::new(&linear());
        let neo_hookean = StableNeoHookean::new(&linear()).unwrap();

        assert_eq!(
            corotational.energy_density(&inverted),
            Err(Error::InvertedElement)
        );
        assert_eq!(
            corotational.first_piola(&inverted).err(),
            Some(Error::InvertedElement)
        );
        assert_eq!(
            corotational
                .first_piola_differential(&inverted, &DIRECTION)
                .err(),
            Some(Error::InvertedElement)
        );

        let energy = neo_hookean.energy_density(&inverted).unwrap();
        let stress = neo_hookean.first_piola(&inverted).unwrap();
        assert!(energy.is_finite() && energy > 0.0);
        assert_stress_is_the_energy_gradient(&neo_hookean, &inverted, &stress);
        assert_differential_is_the_stress_derivative(&neo_hookean, &inverted);
    }

    /// A degenerate state, flattened to a plane, is still evaluated by the stable
    /// Neo-Hookean material.
    #[test]
    fn stable_neo_hookean_survives_a_flattened_element() {
        let flat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        let neo_hookean = StableNeoHookean::new(&linear()).unwrap();

        assert!(neo_hookean.energy_density(&flat).unwrap().is_finite());
        assert!(
            neo_hookean
                .first_piola(&flat)
                .unwrap()
                .iter()
                .flatten()
                .all(|p| p.is_finite())
        );
    }

    /// A material so auxetic that the model would divide by a non-positive number is
    /// rejected.
    #[test]
    fn stable_neo_hookean_rejects_strongly_auxetic_materials() {
        let auxetic = LinearIsotropic::from_lame(-0.9, 1.0).unwrap();
        let limit = LinearIsotropic::from_lame(-0.8, 1.0).unwrap();

        assert_eq!(
            StableNeoHookean::new(&auxetic).err(),
            Some(Error::InvalidMaterial)
        );
        assert!(StableNeoHookean::new(&limit).is_ok());
    }
}
