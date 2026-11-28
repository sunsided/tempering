//! Functions with known derivatives and minimizers, shared by the unit tests.

use crate::gradient::{Differentiable, HessianVector};

/// The chained Rosenbrock function `sum 100 (x[i+1] - x[i]^2)^2 + (1 - x[i])^2`.
///
/// Its minimum is zero at `x = (1, ..., 1)`, at the end of a curved, badly scaled valley,
/// which makes it the classic test of a quasi-Newton method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rosenbrock {
    /// Number of unknowns. At least two.
    dim: usize,
}

impl Rosenbrock {
    /// The function of `dim` unknowns.
    pub(crate) const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl Differentiable<f64> for Rosenbrock {
    fn dim(&self) -> usize {
        self.dim
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        x.windows(2)
            .map(|pair| {
                let valley = pair[1] - pair[0] * pair[0];
                let offset = 1.0 - pair[0];

                100.0 * valley * valley + offset * offset
            })
            .sum()
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        gradient.fill(0.0);

        for i in 0..self.dim - 1 {
            let valley = x[i + 1] - x[i] * x[i];

            gradient[i] += -400.0 * x[i] * valley - 2.0 * (1.0 - x[i]);
            gradient[i + 1] += 200.0 * valley;
        }

        self.value(x, scratch)
    }
}

impl HessianVector<f64> for Rosenbrock {
    fn hessian_vector(&self, x: &[f64], direction: &[f64], out: &mut [f64], _scratch: &mut [f64]) {
        out.fill(0.0);

        for i in 0..self.dim - 1 {
            let diagonal = 1200.0 * x[i] * x[i] - 400.0 * x[i + 1] + 2.0;
            let coupling = -400.0 * x[i];

            out[i] += diagonal * direction[i] + coupling * direction[i + 1];
            out[i + 1] += coupling * direction[i] + 200.0 * direction[i + 1];
        }
    }
}

/// The separable quadratic `sum weight[i] / 2 * (x[i] - center[i])^2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bowl<'a> {
    /// Curvature of each coordinate. Positive.
    pub(crate) weights: &'a [f64],
    /// The minimizer.
    pub(crate) center: &'a [f64],
}

impl Differentiable<f64> for Bowl<'_> {
    fn dim(&self) -> usize {
        self.weights.len()
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        x.iter()
            .zip(self.weights)
            .zip(self.center)
            .map(|((&xi, &w), &c)| 0.5 * w * (xi - c) * (xi - c))
            .sum()
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        for (((g, &xi), &w), &c) in gradient
            .iter_mut()
            .zip(x)
            .zip(self.weights)
            .zip(self.center)
        {
            *g = w * (xi - c);
        }

        self.value(x, scratch)
    }
}
