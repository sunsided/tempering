//! Linear isotropic elasticity (Hooke's law).

use super::{double_dot, trace};
use crate::{Error, Scalar};

/// A linear isotropic elastic material, stored as its two Lamé parameters.
///
/// Stress and strain are related by `sigma = lambda * tr(eps) * I + 2 * mu * eps`. The same
/// formula serves three-dimensional solids and both planar idealizations; only the value of
/// `lambda` differs:
///
/// | Setting | Constructor |
/// |---|---|
/// | 3D solid, or 2D plane strain | [`from_young_poisson`](Self::from_young_poisson) |
/// | 2D plane stress (thin plate) | [`plane_stress`](Self::plane_stress) |
///
/// In two dimensions the stress is a force per unit thickness; multiply loads or stiffness
/// by the thickness where it is not one.
///
/// # Examples
///
/// ```
/// use femto_core::material::LinearIsotropic;
///
/// let steel = LinearIsotropic::from_young_poisson(210e9_f64, 0.3)?;
/// let stress = steel.stress(&[[1e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
///
/// // Uniaxial strain: the constrained modulus lambda + 2 mu acts along the axis.
/// assert!((stress[0][0] - 1e-3 * (steel.lambda() + 2.0 * steel.mu())).abs() < 1.0);
/// assert!((stress[1][1] - 1e-3 * steel.lambda()).abs() < 1.0);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearIsotropic<S> {
    /// First Lamé parameter, in units of pressure. Couples the normal strains.
    lambda: S,
    /// Second Lamé parameter, the shear modulus, in units of pressure. Always positive.
    mu: S,
}

impl<S: Scalar> LinearIsotropic<S> {
    /// Creates the material from its Lamé parameters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMaterial`] if a parameter is not finite, if `mu` is not
    /// positive, or if `lambda + mu` is not positive. The last condition is what a stable
    /// planar material needs; a 3D solid additionally needs `3 * lambda + 2 * mu > 0`, which
    /// [`from_young_poisson`](Self::from_young_poisson) guarantees.
    pub fn from_lame(lambda: S, mu: S) -> Result<Self, Error> {
        let finite = lambda.is_finite() && mu.is_finite();

        if finite && mu > S::ZERO && lambda + mu > S::ZERO {
            return Ok(Self { lambda, mu });
        }

        Err(Error::InvalidMaterial)
    }

    /// Creates the material of a 3D solid, or of a 2D body in plane strain, from Young's
    /// modulus and Poisson's ratio.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMaterial`] unless `young` is positive and finite and
    /// `-1 < poisson < 0.5`. A ratio close to 0.5 is accepted but makes linear elements
    /// lock.
    pub fn from_young_poisson(young: S, poisson: S) -> Result<Self, Error> {
        let two = S::from_f64(2.0);

        if !is_stable(young, poisson, S::from_f64(0.5)) {
            return Err(Error::InvalidMaterial);
        }

        let mu = young / (two * (S::ONE + poisson));
        let lambda = young * poisson / ((S::ONE + poisson) * (S::ONE - two * poisson));

        Self::from_lame(lambda, mu)
    }

    /// Creates the material of a thin plate in plane stress from Young's modulus and
    /// Poisson's ratio.
    ///
    /// The out-of-plane stress is zero; the returned `lambda` is the effective planar value
    /// `E * nu / (1 - nu^2)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMaterial`] unless `young` is positive and finite and
    /// `-1 < poisson < 1`.
    pub fn plane_stress(young: S, poisson: S) -> Result<Self, Error> {
        let two = S::from_f64(2.0);

        if !is_stable(young, poisson, S::ONE) {
            return Err(Error::InvalidMaterial);
        }

        let mu = young / (two * (S::ONE + poisson));
        let lambda = young * poisson / (S::ONE - poisson * poisson);

        Self::from_lame(lambda, mu)
    }

    /// The first Lamé parameter.
    #[must_use]
    pub fn lambda(&self) -> S {
        self.lambda
    }

    /// The second Lamé parameter, the shear modulus.
    #[must_use]
    pub fn mu(&self) -> S {
        self.mu
    }

    /// Returns the stress for a symmetric small-strain tensor.
    #[must_use]
    pub fn stress<const D: usize>(&self, strain: &[[S; D]; D]) -> [[S; D]; D] {
        let pressure = self.lambda * trace(strain);
        let two_mu = self.mu + self.mu;

        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let shear = two_mu * strain[i][j];

                if i == j { shear + pressure } else { shear }
            })
        })
    }

    /// Returns the strain energy per unit volume for a symmetric small-strain tensor:
    /// `lambda / 2 * tr(eps)^2 + mu * eps : eps`.
    #[must_use]
    pub fn energy_density<const D: usize>(&self, strain: &[[S; D]; D]) -> S {
        let dilation = trace(strain);

        S::from_f64(0.5) * self.lambda * dilation * dilation + self.mu * double_dot(strain, strain)
    }
}

/// Returns `true` if the engineering constants describe a stable material.
///
/// `young` must be positive and finite and `poisson` must lie strictly between `-1` and
/// `poisson_limit`, which is `0.5` for a solid and `1` for a plate in plane stress. Outside
/// that range the conversion to Lamé parameters divides by zero or changes sign, and with
/// two wrong signs it can even produce parameters that look valid.
fn is_stable<S: Scalar>(young: S, poisson: S, poisson_limit: S) -> bool {
    young.is_finite() && young > S::ZERO && poisson > -S::ONE && poisson < poisson_limit
}

#[cfg(test)]
mod tests {
    use super::{LinearIsotropic, is_stable};
    use crate::Error;
    use crate::material::double_dot;
    use crate::testing::assert_close;

    /// Young's modulus used by the tests.
    const YOUNG: f64 = 200.0;
    /// Poisson's ratio used by the tests.
    const POISSON: f64 = 0.25;

    /// Lamé parameters follow the textbook conversion.
    #[test]
    fn young_poisson_converts_to_lame() {
        let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();

        assert_close(material.mu(), 80.0, 1e-12);
        assert_close(material.lambda(), 80.0, 1e-12);
    }

    /// Uniaxial stress in 3D: the axial stress is `E * eps` when the lateral strains are
    /// `-nu * eps`, and the lateral stresses vanish.
    #[test]
    fn uniaxial_stress_recovers_youngs_modulus() {
        let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();
        let axial = 1e-3;
        let lateral = -POISSON * axial;
        let strain = [[axial, 0.0, 0.0], [0.0, lateral, 0.0], [0.0, 0.0, lateral]];

        let stress = material.stress(&strain);

        assert_close(stress[0][0], YOUNG * axial, 1e-12);
        assert_close(stress[1][1], 0.0, 1e-12);
        assert_close(stress[2][2], 0.0, 1e-12);
    }

    /// Plane stress: a planar strain with lateral contraction `-nu * eps` gives a uniaxial
    /// stress `E * eps`.
    #[test]
    fn plane_stress_recovers_youngs_modulus() {
        let material = LinearIsotropic::plane_stress(YOUNG, POISSON).unwrap();
        let axial = 1e-3;

        let stress = material.stress(&[[axial, 0.0], [0.0, -POISSON * axial]]);

        assert_close(stress[0][0], YOUNG * axial, 1e-12);
        assert_close(stress[1][1], 0.0, 1e-12);
    }

    /// The energy density is half the contraction of stress and strain.
    #[test]
    fn energy_is_half_stress_times_strain() {
        let material = LinearIsotropic::from_young_poisson(YOUNG, POISSON).unwrap();
        let strain = [[1e-3, 2e-3, 0.0], [2e-3, -4e-3, 5e-4], [0.0, 5e-4, 3e-3]];

        let stress = material.stress(&strain);

        assert_close(
            material.energy_density(&strain),
            0.5 * double_dot(&stress, &strain),
            1e-15,
        );
    }

    /// Parameters outside the stable range are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let invalid = Err(Error::InvalidMaterial);

        assert_eq!(LinearIsotropic::from_young_poisson(0.0, 0.3), invalid);
        assert_eq!(LinearIsotropic::from_young_poisson(1.0, 0.5), invalid);
        assert_eq!(LinearIsotropic::from_young_poisson(1.0, -1.0), invalid);
        assert_eq!(LinearIsotropic::from_young_poisson(f64::NAN, 0.3), invalid);
        assert_eq!(LinearIsotropic::from_young_poisson(1.0, f64::NAN), invalid);
        assert_eq!(LinearIsotropic::plane_stress(1.0, 1.0), invalid);
        assert_eq!(LinearIsotropic::from_lame(1.0, 0.0), invalid);
        assert_eq!(LinearIsotropic::from_lame(-2.0, 1.0), invalid);
        assert_eq!(LinearIsotropic::from_lame(f64::INFINITY, 1.0), invalid);
        assert!(LinearIsotropic::plane_stress(1.0, 0.6).is_ok());
    }

    /// The Lamé check is about the sum of the parameters, with zero excluded.
    #[test]
    fn lame_parameters_are_checked_by_their_sum() {
        let invalid = Err(Error::InvalidMaterial);

        assert!(LinearIsotropic::from_lame(-0.5, 1.0).is_ok());
        assert_eq!(LinearIsotropic::from_lame(-1.0, 1.0), invalid);
        assert_eq!(LinearIsotropic::from_lame(-3.0, -1.0), invalid);
    }

    /// Two wrong signs must not cancel: a negative modulus with a ratio below `-1` converts
    /// to Lamé parameters that pass their own check.
    #[test]
    fn wrong_signs_do_not_cancel() {
        let invalid = Err(Error::InvalidMaterial);

        assert!(LinearIsotropic::from_lame(-0.4, 0.5).is_ok());
        assert_eq!(LinearIsotropic::from_young_poisson(-1.0, -2.0), invalid);
        assert_eq!(LinearIsotropic::plane_stress(-1.0, -2.0), invalid);
    }

    /// Every bound of the stable range is exclusive, and every condition is necessary.
    #[test]
    fn stable_range_is_open() {
        let cases = [
            ((1.0, 0.0, 0.5), true),
            ((f64::MIN_POSITIVE, -0.999, 0.5), true),
            ((1.0, 0.499, 0.5), true),
            ((1.0, 0.75, 1.0), true),
            ((0.0, 0.0, 0.5), false),
            ((-1.0, 0.0, 0.5), false),
            ((f64::INFINITY, 0.0, 0.5), false),
            ((f64::NAN, 0.0, 0.5), false),
            ((1.0, -1.0, 0.5), false),
            ((1.0, -2.0, 0.5), false),
            ((1.0, 0.5, 0.5), false),
            ((1.0, 0.75, 0.5), false),
            ((1.0, f64::NAN, 0.5), false),
            ((-1.0, -2.0, 0.5), false),
            ((-1.0, 0.75, 0.5), false),
        ];

        for ((young, poisson, limit), stable) in cases {
            assert_eq!(
                is_stable(young, poisson, limit),
                stable,
                "E = {young}, nu = {poisson}, limit {limit}"
            );
        }
    }
}
