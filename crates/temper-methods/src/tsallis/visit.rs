//! The Tsallis visiting distribution for continuous coordinates.

use rand_core::Rng;
use temper_core::Error;
use temper_moves::{Float, Point, Shift, Temperature, reflect};
use temper_san::{Proposal, TemperatureOf, TransactionalProblem};

/// Largest step in units of the coordinate range, as in `scipy`: a draw from the far tail
/// is clipped to it before the reflection into the bounds.
const TAIL_LIMIT: f64 = 1e8;

/// Proposes a jump of all `D` coordinates from the Tsallis visiting distribution of index
/// `q_v` at the current temperature, reflected into per-coordinate bounds.
///
/// The step of each coordinate is drawn by the algorithm of `scipy`'s `dual_annealing`:
/// the ratio of a scaled normal and a power of the absolute value of another normal, which
/// produces the distribution's power-law tail. Each coordinate draws four words. The
/// distribution is symmetric, and so is the reflection into the bounds.
///
/// The temperature is read from the annealer through `propose_at`. A plain `propose`
/// uses the temperature given at construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsallisVisit<'b, F, const D: usize> {
    /// Visiting index `q_v`, in `(1, 3)`.
    q_v: F,
    /// Interval of each coordinate. Finite and ordered.
    bounds: &'b [(F, F); D],
    /// Temperature used by a plain `propose`.
    temperature: F,
}

impl<'b, F: Float, const D: usize> TsallisVisit<'b, F, D> {
    /// Creates the visiting distribution of index `q_v` over `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `q_v` is not in `(1, 3)`, `temperature` is
    /// not positive and finite, or an interval is not finite and ordered.
    pub fn new(q_v: F, bounds: &'b [(F, F); D], temperature: F) -> Result<Self, Error> {
        let valid_q_v = q_v > F::ONE && q_v < F::from_f64(3.0);
        let valid_temperature = temperature.is_finite() && temperature > F::ZERO;
        let valid_bounds = bounds
            .iter()
            .all(|&(low, high)| low.is_finite() && high.is_finite() && low <= high);

        if !(valid_q_v && valid_temperature && valid_bounds) {
            return Err(Error::InvalidParameter);
        }

        Ok(Self {
            q_v,
            bounds,
            temperature,
        })
    }

    /// Returns the visiting index.
    #[must_use]
    pub const fn q_v(&self) -> F {
        self.q_v
    }

    /// Returns the scale `σ` of the numerator at `temperature`.
    ///
    /// This is the closed form of `scipy`'s `VisitingDistribution`, factor by factor.
    fn sigma(&self, temperature: F) -> F {
        let q = self.q_v;
        let (one, two, three) = (F::ONE, F::TWO, F::from_f64(3.0));
        let four = F::from_f64(4.0);

        let factor1 = (temperature.ln() / (q - one)).exp();
        let factor2 = ((four - q) * (q - one).ln()).exp();
        let factor3 = ((two - q) * two.ln() / (q - one)).exp();
        let factor4 = F::PI.sqrt() * factor1 * factor2 / (factor3 * (three - q));
        let factor5 = one / (q - one) - F::HALF;
        let factor6 = F::PI * (one - factor5)
            / (F::PI * (one - factor5)).sin()
            / (two - factor5).ln_gamma().exp();

        (-(q - one) * (factor6 / factor4).ln() / (three - q)).exp()
    }

    /// Draws one step in units of the coordinate range, at a precomputed `sigma`.
    fn step<R: Rng + ?Sized>(&self, sigma: F, rng: &mut R) -> F {
        let numerator = sigma * F::standard_normal(rng);
        let denominator = ((self.q_v - F::ONE) * F::standard_normal(rng).abs().ln()
            / (F::from_f64(3.0) - self.q_v))
            .exp();
        let limit = F::from_f64(TAIL_LIMIT);
        let step = numerator / denominator;

        if step > limit {
            limit
        } else if step < -limit {
            -limit
        } else {
            step
        }
    }

    /// Draws a jump of all coordinates at `temperature`.
    fn draw<P, R>(&self, problem: &P, temperature: F, rng: &mut R) -> Shift<F, D>
    where
        P: Point<F> + ?Sized,
        R: Rng + ?Sized,
    {
        let sigma = self.sigma(temperature);
        let from: [F; D] = core::array::from_fn(|index| problem.coordinate(index));
        let to = core::array::from_fn(|index| {
            let (low, high) = self.bounds[index];
            let moved = from[index] + self.step(sigma, rng) * (high - low);

            reflect(moved, low, high)
        });

        Shift { from, to }
    }
}

impl<P, F, const D: usize> Proposal<P> for TsallisVisit<'_, F, D>
where
    F: Float,
    P: Point<F> + TransactionalProblem + ?Sized,
    P::Move: From<Shift<F, D>>,
    TemperatureOf<P>: Temperature,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        self.draw(problem, self.temperature, rng).into()
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> P::Move {
        let temperature = F::from_f64(temperature.to_f64());

        if temperature > F::ZERO {
            self.temperature = temperature;
        }

        self.draw(problem, self.temperature, rng).into()
    }
}

#[cfg(test)]
mod tests {
    use super::TsallisVisit;

    /// The scale grows with the temperature and is finite across the index range.
    #[test]
    fn sigma_grows_with_temperature() {
        let bounds = [(0.0, 1.0)];

        for q_v in [1.5, 2.0, 2.62, 2.9] {
            let visit = TsallisVisit::new(q_v, &bounds, 1.0_f64).unwrap();
            let (cold, hot) = (visit.sigma(0.1), visit.sigma(100.0));

            assert!(cold.is_finite() && hot.is_finite(), "q_v {q_v}");
            assert!(hot > cold, "q_v {q_v}: {cold} vs {hot}");
        }
    }
}
