//! The stable Neo-Hookean material of Smith, de Goes and Kim.

use femto_core::material::LinearIsotropic;
use femto_core::{Error, Scalar};

use super::Hyperelastic;
use crate::tensor::{self, Mat3};

/// The stable Neo-Hookean energy.
///
/// Reference: B. Smith, F. de Goes and T. Kim, "Stable Neo-Hookean Flesh Simulation", ACM
/// Transactions on Graphics 37(2), 2018, equation 14. With `I_C = |F|^2 = tr(F^T F)` and
/// `J = det(F)`:
///
/// ```text
/// Psi(F) = mu / 2 * (I_C - 3) + lambda / 2 * (J - alpha)^2 - mu / 2 * ln(I_C + 1) + const
/// alpha  = 1 + 3 mu / (4 lambda)
///
/// P(F)   = mu * (1 - 1 / (I_C + 1)) * F + lambda * (J - alpha) * cof(F)
/// ```
///
/// `cof(F)` is the cofactor tensor, the derivative of `J`. The shift `alpha` makes the
/// undeformed state stress-free, and the constant makes its energy zero. The paper's
/// energy omits the constant; forces do not depend on it.
///
/// # Why this model
///
/// The classic Neo-Hookean energy contains `ln(J)`, which is undefined for inverted
/// elements and blows up near them. This energy is a polynomial in `F` plus a logarithm of
/// a quantity that is never smaller than one, so it is finite and smooth for every `F`,
/// including inverted and flattened elements, and it pushes such elements back. It also
/// preserves volume well at high Poisson ratios, where the corotational model softens.
///
/// # Parameters
///
/// `mu` and `lambda` above are not the Lamé parameters. For the linearization at rest to
/// reproduce Hooke's law with Lamé parameters `mu_L` and `lambda_L`, the paper (section
/// 3.4) sets
///
/// ```text
/// mu = 4 / 3 * mu_L        lambda = lambda_L + 5 / 6 * mu_L
/// ```
///
/// [`new`](Self::new) does this conversion; a test checks the linearization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StableNeoHookean<S> {
    /// The model's `mu`: four thirds of the Lamé shear modulus.
    mu: S,
    /// The model's `lambda`: the first Lamé parameter plus five sixths of the shear modulus.
    lambda: S,
    /// The rest-state shift `alpha = 1 + 3 mu / (4 lambda)`.
    alpha: S,
    /// The energy density of the undeformed state before the constant is subtracted.
    rest_energy: S,
}

impl<S: Scalar> StableNeoHookean<S> {
    /// Creates the material whose small-strain behavior matches `linear`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMaterial`] if `lambda_L + 5 / 6 * mu_L` is not positive. The
    /// model divides by it, which rules out strongly auxetic materials (a Poisson's ratio
    /// below about `-0.7`).
    pub fn new(linear: &LinearIsotropic<S>) -> Result<Self, Error> {
        let mu = S::from_f64(4.0 / 3.0) * linear.mu();
        let lambda = linear.lambda() + S::from_f64(5.0 / 6.0) * linear.mu();
        let alpha = S::ONE + S::from_f64(0.75) * mu / lambda;

        if !(lambda > S::ZERO && alpha.is_finite()) {
            return Err(Error::InvalidMaterial);
        }

        let mut material = Self {
            mu,
            lambda,
            alpha,
            rest_energy: S::ZERO,
        };
        material.rest_energy = material.raw_energy(&tensor::identity());

        Ok(material)
    }

    /// Evaluates the energy of the paper, without the constant that zeroes the rest state.
    fn raw_energy(&self, f: &Mat3<S>) -> S {
        let half = S::from_f64(0.5);
        let invariant = tensor::double_dot(f, f);
        let volume_term = tensor::determinant(f) - self.alpha;

        half * self.mu * (invariant - S::from_f64(3.0))
            + half * self.lambda * volume_term * volume_term
            - half * self.mu * (invariant + S::ONE).ln()
    }
}

impl<S: Scalar> Hyperelastic<S> for StableNeoHookean<S> {
    fn energy_density(&self, f: &Mat3<S>) -> Result<S, Error> {
        Ok(self.raw_energy(f) - self.rest_energy)
    }

    fn first_piola(&self, f: &Mat3<S>) -> Result<Mat3<S>, Error> {
        let invariant = tensor::double_dot(f, f);
        let shear = self.mu * (S::ONE - S::ONE / (invariant + S::ONE));
        let pressure = self.lambda * (tensor::determinant(f) - self.alpha);

        Ok(tensor::add_scaled(
            &tensor::scale(f, shear),
            pressure,
            &tensor::cofactor(f),
        ))
    }

    fn first_piola_differential(&self, f: &Mat3<S>, df: &Mat3<S>) -> Result<Mat3<S>, Error> {
        let shifted = tensor::double_dot(f, f) + S::ONE;
        let cofactor = tensor::cofactor(f);
        let shear = self.mu * (S::ONE - S::ONE / shifted);
        let shear_change = (self.mu + self.mu) * tensor::double_dot(f, df) / (shifted * shifted);
        let pressure = self.lambda * (tensor::determinant(f) - self.alpha);
        let pressure_change = self.lambda * tensor::double_dot(&cofactor, df);

        let mut result = tensor::scale(df, shear);
        result = tensor::add_scaled(&result, shear_change, f);
        result = tensor::add_scaled(&result, pressure_change, &cofactor);

        Ok(tensor::add_scaled(
            &result,
            pressure,
            &tensor::cofactor_differential(f, df),
        ))
    }
}
