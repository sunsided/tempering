//! Corotational linear elasticity.

use crate::material::LinearIsotropic;
use crate::{Error, Scalar};

use super::Hyperelastic;
use crate::dynamics::tensor::{self, Mat3};

/// Linear elasticity measured in the rotated frame of each element.
///
/// With the polar decomposition `F = R S`, the energy density is
///
/// ```text
/// Psi(F) = mu * |S - I|^2 + lambda / 2 * tr(S - I)^2
/// ```
///
/// and the stress is `P = R (2 mu (S - I) + lambda tr(S - I) I)`. The rotation is factored
/// out exactly, so rigid motions of any size cost no energy, while the response to stretch
/// stays linear. That makes the material cheap and well behaved for moderate strains, and
/// the usual first step beyond linear elasticity in games.
///
/// The stress differential includes the derivative of the rotation, so Newton's method
/// sees the exact tangent rather than the "warped stiffness" approximation.
///
/// # Inversion
///
/// The polar decomposition needs `det(F) > 0`. An inverted or flattened element is
/// reported as [`Error::InvertedElement`]; a line search treats that as a rejected step.
/// Use [`StableNeoHookean`](super::StableNeoHookean) where elements may invert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corotational<S> {
    /// First Lamé parameter.
    lambda: S,
    /// Second Lamé parameter, the shear modulus.
    mu: S,
}

/// The polar decomposition of a deformation gradient, with the stress in the rotated
/// frame.
struct Decomposition<S> {
    /// The rotation `R`.
    rotation: Mat3<S>,
    /// The symmetric stretch `S = R^T F`.
    stretch: Mat3<S>,
    /// The symmetric stress in the rotated frame, `2 mu (S - I) + lambda tr(S - I) I`.
    local_stress: Mat3<S>,
}

impl<S: Scalar> Corotational<S> {
    /// Creates the material with the Lamé parameters of a linear one.
    #[must_use]
    pub fn new(linear: &LinearIsotropic<S>) -> Self {
        Self {
            lambda: linear.lambda(),
            mu: linear.mu(),
        }
    }

    /// Returns the linear stress `2 mu e + lambda tr(e) I` for a symmetric strain `e`.
    fn hooke(&self, strain: &Mat3<S>) -> Mat3<S> {
        let two_mu = self.mu + self.mu;

        tensor::add_scaled(
            &tensor::scale(strain, two_mu),
            self.lambda * tensor::trace(strain),
            &tensor::identity(),
        )
    }

    /// Decomposes `f` and evaluates the stress in the rotated frame.
    fn decompose(&self, f: &Mat3<S>) -> Result<Decomposition<S>, Error> {
        let rotation = tensor::polar_rotation(f).ok_or(Error::InvertedElement)?;
        let stretch = tensor::mul(&tensor::transpose(&rotation), f);
        let strain = tensor::add_scaled(&stretch, -S::ONE, &tensor::identity());

        Ok(Decomposition {
            rotation,
            stretch,
            local_stress: self.hooke(&strain),
        })
    }
}

/// Returns the skew tensor `W = R^T dR` of the change of the rotation, given
/// `a = R^T dF`.
///
/// Differentiating `F = R S` gives `a - a^T = W S + S W`. For a symmetric `S` the axial
/// vector of the right-hand side is `(tr(S) I - S) w`, with `w` the axial vector of `W`,
/// which is a 3 x 3 linear system. Where that system is singular, at the edge of
/// inversion, the rotation is treated as constant.
fn rotation_rate<S: Scalar>(stretch: &Mat3<S>, a: &Mat3<S>) -> Mat3<S> {
    let axial = [a[2][1] - a[1][2], a[0][2] - a[2][0], a[1][0] - a[0][1]];
    let system = tensor::add_scaled(
        &tensor::scale(&tensor::identity(), tensor::trace(stretch)),
        -S::ONE,
        stretch,
    );

    tensor::inverse(&system).map_or([[S::ZERO; 3]; 3], |inverse| {
        tensor::skew(&tensor::mul_vec(&inverse, &axial))
    })
}

impl<S: Scalar> Hyperelastic<S> for Corotational<S> {
    fn energy_density(&self, f: &Mat3<S>) -> Result<S, Error> {
        let Decomposition { stretch, .. } = self.decompose(f)?;
        let strain = tensor::add_scaled(&stretch, -S::ONE, &tensor::identity());
        let dilation = tensor::trace(&strain);

        Ok(self.mu * tensor::double_dot(&strain, &strain)
            + S::from_f64(0.5) * self.lambda * dilation * dilation)
    }

    fn first_piola(&self, f: &Mat3<S>) -> Result<Mat3<S>, Error> {
        let Decomposition {
            rotation,
            local_stress,
            ..
        } = self.decompose(f)?;

        Ok(tensor::mul(&rotation, &local_stress))
    }

    fn first_piola_differential(&self, f: &Mat3<S>, df: &Mat3<S>) -> Result<Mat3<S>, Error> {
        let Decomposition {
            rotation,
            stretch,
            local_stress,
        } = self.decompose(f)?;
        let a = tensor::mul(&tensor::transpose(&rotation), df);
        let rate = rotation_rate(&stretch, &a);
        let stretch_change = tensor::add_scaled(&a, -S::ONE, &tensor::mul(&rate, &stretch));
        let local = tensor::add_scaled(
            &tensor::mul(&rate, &local_stress),
            S::ONE,
            &self.hooke(&stretch_change),
        );

        Ok(tensor::mul(&rotation, &local))
    }
}
