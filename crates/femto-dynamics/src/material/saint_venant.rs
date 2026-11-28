//! The St. Venant–Kirchhoff material.

use femto_core::material::LinearIsotropic;
use femto_core::{Error, Scalar};

use super::Hyperelastic;
use crate::tensor::{self, Mat3};

/// Hooke's law applied to the Green–Lagrange strain.
///
/// With `E = (F^T F - I) / 2`, the energy density and the second Piola–Kirchhoff stress are
///
/// ```text
/// Psi(F) = lambda / 2 * tr(E)^2 + mu * E : E
/// S      = lambda * tr(E) * I + 2 mu * E,      P = F S
/// ```
///
/// It is the simplest frame-indifferent extension of linear elasticity, exact for rigid
/// motions of any size and polynomial in `F`, so it never fails to evaluate. Its weakness
/// is compression: under a uniaxial squeeze the resisting stress peaks at a stretch of
/// `1 / sqrt(3)` and falls to zero as the element collapses, with a finite energy there,
/// and a mirrored element costs no energy at all. An element pressed far enough snaps
/// through and inverts. Use it for large rotations with moderate strains, such
/// as thin structures bending; use [`StableNeoHookean`](super::StableNeoHookean) where
/// elements are squeezed hard.
///
/// # Examples
///
/// ```
/// use femto_core::material::LinearIsotropic;
/// use femto_dynamics::material::{Hyperelastic, SaintVenantKirchhoff};
///
/// let material = SaintVenantKirchhoff::new(&LinearIsotropic::from_young_poisson(100.0_f64, 0.3)?);
/// let stretched = [[1.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
///
/// assert!(material.energy_density(&stretched)? > 0.0);
/// # Ok::<(), femto_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaintVenantKirchhoff<S> {
    /// First Lamé parameter.
    lambda: S,
    /// Second Lamé parameter, the shear modulus.
    mu: S,
}

impl<S: Scalar> SaintVenantKirchhoff<S> {
    /// Creates the material with the Lamé parameters of a linear one.
    #[must_use]
    pub fn new(linear: &LinearIsotropic<S>) -> Self {
        Self {
            lambda: linear.lambda(),
            mu: linear.mu(),
        }
    }

    /// Returns Hooke's law `lambda tr(e) I + 2 mu e` for a symmetric tensor `e`.
    fn hooke(&self, strain: &Mat3<S>) -> Mat3<S> {
        tensor::add_scaled(
            &tensor::scale(strain, self.mu + self.mu),
            self.lambda * tensor::trace(strain),
            &tensor::identity(),
        )
    }
}

/// Returns the Green–Lagrange strain `(F^T F - I) / 2`.
fn green_strain<S: Scalar>(f: &Mat3<S>) -> Mat3<S> {
    let stretch = tensor::mul(&tensor::transpose(f), f);

    tensor::scale(
        &tensor::add_scaled(&stretch, -S::ONE, &tensor::identity()),
        S::from_f64(0.5),
    )
}

/// Returns the change `(dF^T F + F^T dF) / 2` of the Green–Lagrange strain.
fn green_strain_differential<S: Scalar>(f: &Mat3<S>, df: &Mat3<S>) -> Mat3<S> {
    let product = tensor::mul(&tensor::transpose(df), f);

    tensor::scale(
        &tensor::add_scaled(&product, S::ONE, &tensor::transpose(&product)),
        S::from_f64(0.5),
    )
}

impl<S: Scalar> Hyperelastic<S> for SaintVenantKirchhoff<S> {
    fn energy_density(&self, f: &Mat3<S>) -> Result<S, Error> {
        let strain = green_strain(f);
        let dilation = tensor::trace(&strain);

        Ok(S::from_f64(0.5) * self.lambda * dilation * dilation
            + self.mu * tensor::double_dot(&strain, &strain))
    }

    fn first_piola(&self, f: &Mat3<S>) -> Result<Mat3<S>, Error> {
        Ok(tensor::mul(f, &self.hooke(&green_strain(f))))
    }

    fn first_piola_differential(&self, f: &Mat3<S>, df: &Mat3<S>) -> Result<Mat3<S>, Error> {
        let stress = self.hooke(&green_strain(f));
        let stress_change = self.hooke(&green_strain_differential(f, df));

        Ok(tensor::add_scaled(
            &tensor::mul(df, &stress),
            S::ONE,
            &tensor::mul(f, &stress_change),
        ))
    }
}
