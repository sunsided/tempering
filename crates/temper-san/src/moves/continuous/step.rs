//! Step distributions and step sizes for continuous perturbations.

use crate::Error;
use rand_core::Rng;

use super::Temperature;
use crate::moves::Float;

/// The shape of a perturbation, before scaling. Every kernel is symmetric around zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// Uniform on `[-1, 1)`. Draws one word.
    Uniform,
    /// Standard normal. Draws two words.
    Gaussian,
    /// Standard Cauchy: mostly small steps with occasional very long jumps, as in fast
    /// simulated annealing. Draws one word.
    Cauchy,
}

impl Kernel {
    /// Draws one unscaled step.
    pub fn sample<F: Float, R: Rng + ?Sized>(self, rng: &mut R) -> F {
        match self {
            Self::Uniform => F::TWO * F::unit(rng) - F::ONE,
            Self::Gaussian => F::standard_normal(rng),
            Self::Cauchy => F::standard_cauchy(rng),
        }
    }
}

/// How far a continuous perturbation goes: a [`Kernel`] times a scale.
///
/// The scale can follow the temperature: with [`cooled`](Self::cooled), a proposal at
/// temperature `T` uses `scale · (T / reference)^exponent`. An exponent of one half keeps
/// the typical energy cost of a step proportional to the temperature on a quadratic
/// basin, which keeps the acceptance rate roughly constant as the run cools.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step<F> {
    /// The unscaled distribution.
    kernel: Kernel,
    /// Step size at the reference temperature, or always without cooling. Positive.
    scale: F,
    /// Reference temperature and exponent of the cooling, if any.
    cooling: Option<(F, F)>,
}

impl<F: Float> Step<F> {
    /// Creates a step of `kernel` times `scale`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `scale` is not finite and positive.
    pub fn new(kernel: Kernel, scale: F) -> Result<Self, Error> {
        if !(scale.is_finite() && scale > F::ZERO) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            kernel,
            scale,
            cooling: None,
        })
    }

    /// Scales the step with the temperature: `scale · (T / reference)^exponent`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `reference` is not finite and positive or
    /// `exponent` is not finite and non-negative.
    pub fn cooled(self, reference: F, exponent: F) -> Result<Self, Error> {
        let valid_reference = reference.is_finite() && reference > F::ZERO;
        let valid_exponent = exponent.is_finite() && exponent >= F::ZERO;

        if !(valid_reference && valid_exponent) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            cooling: Some((reference, exponent)),
            ..self
        })
    }

    /// Returns the kernel.
    #[must_use]
    pub const fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Returns the step size without cooling.
    #[must_use]
    pub const fn scale(&self) -> F {
        self.scale
    }

    /// Returns the step size at `temperature`.
    ///
    /// Without cooling this is [`scale`](Self::scale). With cooling, a temperature of zero
    /// gives a step size of zero, which proposes the current point again.
    #[must_use]
    pub fn scale_at<T: Temperature>(&self, temperature: T) -> F {
        let Some((reference, exponent)) = self.cooling else {
            return self.scale;
        };

        let ratio = F::from_f64(temperature.to_f64()) / reference;

        if ratio.is_nan() || ratio <= F::ZERO {
            return F::ZERO;
        }

        self.scale * ratio.powf(exponent)
    }
}

#[cfg(test)]
mod tests {
    use super::{Kernel, Step};

    /// Cooling follows the power law and freezes at zero temperature.
    #[test]
    fn cooled_scale_follows_the_temperature() {
        let step = Step::new(Kernel::Gaussian, 2.0_f64).unwrap();
        let cooled = step.cooled(4.0, 0.5).unwrap();

        assert_eq!(step.scale_at(1.0_f64), 2.0);
        assert_eq!(cooled.scale_at(4.0_f64), 2.0);
        assert_eq!(cooled.scale_at(1.0_f64), 1.0);
        assert_eq!(cooled.scale_at(0.0_f64), 0.0);
    }

    /// Non-positive scales and bad cooling parameters are refused.
    #[test]
    fn invalid_parameters_are_refused() {
        assert!(Step::new(Kernel::Uniform, 0.0_f32).is_err());
        assert!(Step::new(Kernel::Uniform, f32::NAN).is_err());

        let step = Step::new(Kernel::Uniform, 1.0_f32).unwrap();
        assert!(step.cooled(0.0, 0.5).is_err());
        assert!(step.cooled(1.0, -1.0).is_err());
    }
}
