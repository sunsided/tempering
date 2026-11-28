//! Finite-difference checks of gradients and Hessian-vector products.
//!
//! Each check evaluates the analytic derivative once and compares it with a central
//! difference `(f(x + h e) - f(x - h e)) / 2h`, whose truncation error is of order `h^2`.
//! The result is a [`Discrepancy`]: the largest absolute difference and that difference
//! relative to the largest entry of the derivative, so the same tolerance works for
//! functions of any scale.
//!
//! | Check | Compares | Evaluations | Workspace |
//! |---|---|---|---|
//! | [`gradient`] | every entry of the gradient | `2 * dim + 1` | [`gradient_workspace_len`] |
//! | [`directional`] | the slope along one direction | 3 | [`directional_workspace_len`] |
//! | [`hessian_vector`] | one Hessian-vector product | 3 gradients | [`hessian_vector_workspace_len`] |
//!
//! [`directional`] is the cheap check for large problems: a random direction catches a
//! wrong entry with probability one.
//!
//! # Choosing the step
//!
//! [`default_step`] returns the cube root of the machine epsilon, about `6e-6` for `f64`
//! and `5e-3` for `f32`, which balances truncation and rounding for unknowns of unit
//! scale. The coordinate checks scale it by `max(1, |x[i]|)`.
//!
//! # Examples
//!
//! ```
//! use tempering_core::gradient::{Differentiable, check};
//!
//! /// `f(x) = x0^2 + 3 x0 x1`.
//! struct Small;
//!
//! impl Differentiable<f64> for Small {
//!     fn dim(&self) -> usize {
//!         2
//!     }
//!
//!     fn value(&self, x: &[f64], _: &mut [f64]) -> f64 {
//!         x[0] * x[0] + 3.0 * x[0] * x[1]
//!     }
//!
//!     fn gradient(&self, x: &[f64], g: &mut [f64], s: &mut [f64]) -> f64 {
//!         g[0] = 2.0 * x[0] + 3.0 * x[1];
//!         g[1] = 3.0 * x[0];
//!         self.value(x, s)
//!     }
//! }
//!
//! let mut workspace = [0.0; 4];
//! let report = check::gradient(&Small, &[0.5, -2.0], check::default_step(), &mut workspace)?;
//!
//! assert!(report.relative < 1e-8);
//! # Ok::<(), tempering_core::gradient::Error>(())
//! ```

use crate::Scratch;

use crate::gradient::error::ensure_len;
use crate::gradient::vector::{copy_shifted, dot, max_abs, norm};
use crate::gradient::{Differentiable, Error, Float, HessianVector};

/// How far an analytic derivative is from its finite-difference estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Discrepancy<F> {
    /// The largest absolute difference between an analytic entry and its estimate.
    pub absolute: F,
    /// [`absolute`](Self::absolute) divided by the largest magnitude among the analytic
    /// entries and their estimates. Zero if both are zero.
    pub relative: F,
    /// Index of the entry with the largest absolute difference. Zero for a scalar check.
    pub worst: usize,
}

impl<F: Float> Discrepancy<F> {
    /// Returns `true` if the relative discrepancy is at most `tolerance`.
    ///
    /// With the default step, a correct `f64` derivative typically stays below `1e-7`
    /// and a wrong one is off by order one.
    #[must_use]
    pub fn is_within(&self, tolerance: F) -> bool {
        self.relative <= tolerance
    }

    /// Builds the report from the largest difference and the largest magnitude seen.
    fn new(absolute: F, scale: F, worst: usize) -> Self {
        let relative = if absolute == F::ZERO {
            F::ZERO
        } else {
            absolute / scale.max(F::MIN_POSITIVE)
        };

        Self {
            absolute,
            relative,
            worst,
        }
    }
}

/// The cube root of the machine epsilon of `F`, a good central-difference step for
/// unknowns of unit scale.
#[must_use]
pub fn default_step<F: Float>() -> F {
    F::EPSILON.cbrt()
}

/// Workspace length of [`gradient`]: two vectors plus the function's scratch.
#[must_use]
pub fn gradient_workspace_len<F, P: Differentiable<F>>(function: &P) -> usize {
    2 * function.dim() + function.scratch_len()
}

/// Workspace length of [`directional`]: two vectors plus the function's scratch.
#[must_use]
pub fn directional_workspace_len<F, P: Differentiable<F>>(function: &P) -> usize {
    2 * function.dim() + function.scratch_len()
}

/// Workspace length of [`hessian_vector`]: four vectors plus the function's scratch.
#[must_use]
pub fn hessian_vector_workspace_len<F, P: Differentiable<F>>(function: &P) -> usize {
    4 * function.dim() + function.scratch_len()
}

/// Compares every entry of the gradient at `x` with a central difference along that
/// coordinate, with step `step * max(1, |x[i]|)`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x` does not have
/// [`dim`](Differentiable::dim) entries and a wrapped
/// [`WorkspaceTooSmall`](crate::Error::WorkspaceTooSmall) if `workspace` is shorter
/// than [`gradient_workspace_len`].
pub fn gradient<F: Float, P: Differentiable<F>>(
    function: &P,
    x: &[F],
    step: F,
    workspace: &mut [F],
) -> Result<Discrepancy<F>, Error> {
    let dim = function.dim();
    ensure_len(dim, x.len())?;
    crate::ensure_capacity(gradient_workspace_len(function), workspace.len())?;

    let (analytic, rest) = Scratch::new(workspace).take(dim)?;
    let (point, rest) = rest.take(dim)?;
    let scratch = rest.into_rest();

    function.gradient(x, analytic, scratch);
    point.copy_from_slice(x);

    let mut absolute = F::ZERO;
    let mut scale = max_abs(analytic);
    let mut worst = 0;

    for (index, &exact) in analytic.iter().enumerate() {
        let estimate = coordinate_difference(function, point, index, step, scratch);
        let difference = (estimate - exact).abs();

        scale = scale.max(estimate.abs());

        if difference > absolute || !difference.is_finite() {
            absolute = difference;
            worst = index;
        }
    }

    Ok(Discrepancy::new(absolute, scale, worst))
}

/// Returns the central difference of `function` at `point` along coordinate `index`.
///
/// `point` is restored before the function returns.
fn coordinate_difference<F: Float, P: Differentiable<F>>(
    function: &P,
    point: &mut [F],
    index: usize,
    step: F,
    scratch: &mut [F],
) -> F {
    let center = point[index];
    let h = step * F::ONE.max(center.abs());

    point[index] = center + h;
    let forward = function.value(point, scratch);
    point[index] = center - h;
    let backward = function.value(point, scratch);
    point[index] = center;

    (forward - backward) / (h + h)
}

/// Compares the slope of the function along `direction` at `x`, the dot product of the
/// gradient with the normalized direction, with a central difference of the values.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x` or `direction` does not have
/// [`dim`](Differentiable::dim) entries, [`Error::NonFinite`] if `direction` is zero or not
/// finite, and a wrapped workspace error if `workspace` is shorter than
/// [`directional_workspace_len`].
pub fn directional<F: Float, P: Differentiable<F>>(
    function: &P,
    x: &[F],
    direction: &[F],
    step: F,
    workspace: &mut [F],
) -> Result<Discrepancy<F>, Error> {
    let dim = function.dim();
    ensure_len(dim, x.len())?;
    ensure_len(dim, direction.len())?;
    crate::ensure_capacity(directional_workspace_len(function), workspace.len())?;

    let length = norm(direction);

    if !length.is_finite() || length == F::ZERO {
        return Err(Error::NonFinite);
    }

    let (analytic, rest) = Scratch::new(workspace).take(dim)?;
    let (point, rest) = rest.take(dim)?;
    let scratch = rest.into_rest();

    function.gradient(x, analytic, scratch);
    let slope = dot(analytic, direction) / length;

    let h = step / length;
    copy_shifted(point, x, h, direction);
    let forward = function.value(point, scratch);
    copy_shifted(point, x, -h, direction);
    let backward = function.value(point, scratch);
    let estimate = (forward - backward) / (step + step);

    Ok(Discrepancy::new(
        (estimate - slope).abs(),
        slope.abs().max(estimate.abs()),
        0,
    ))
}

/// Compares the Hessian-vector product along `direction` at `x` with a central difference
/// of gradients, `(g(x + h d) - g(x - h d)) / 2h` for the normalized direction `d`.
///
/// # Errors
///
/// The same as [`directional`], with [`hessian_vector_workspace_len`] as the workspace
/// length.
pub fn hessian_vector<F: Float, P: HessianVector<F>>(
    function: &P,
    x: &[F],
    direction: &[F],
    step: F,
    workspace: &mut [F],
) -> Result<Discrepancy<F>, Error> {
    let dim = function.dim();
    ensure_len(dim, x.len())?;
    ensure_len(dim, direction.len())?;
    crate::ensure_capacity(hessian_vector_workspace_len(function), workspace.len())?;

    let length = norm(direction);

    if !length.is_finite() || length == F::ZERO {
        return Err(Error::NonFinite);
    }

    let (analytic, rest) = Scratch::new(workspace).take(dim)?;
    let (point, rest) = rest.take(dim)?;
    let (forward, rest) = rest.take(dim)?;
    let (backward, rest) = rest.take(dim)?;
    let scratch = rest.into_rest();

    function.hessian_vector(x, direction, analytic, scratch);

    let h = step / length;
    copy_shifted(point, x, h, direction);
    function.gradient(point, forward, scratch);
    copy_shifted(point, x, -h, direction);
    function.gradient(point, backward, scratch);

    Ok(compare_differences(analytic, forward, backward, h))
}

/// Compares `analytic` with `(forward - backward) / 2h`, entry by entry.
fn compare_differences<F: Float>(
    analytic: &[F],
    forward: &[F],
    backward: &[F],
    h: F,
) -> Discrepancy<F> {
    let mut absolute = F::ZERO;
    let mut scale = F::ZERO;
    let mut worst = 0;

    for (index, ((&exact, &ahead), &behind)) in
        analytic.iter().zip(forward).zip(backward).enumerate()
    {
        let estimate = (ahead - behind) / (h + h);
        let difference = (estimate - exact).abs();

        scale = scale.max(exact.abs()).max(estimate.abs());

        if difference > absolute || !difference.is_finite() {
            absolute = difference;
            worst = index;
        }
    }

    Discrepancy::new(absolute, scale, worst)
}

#[cfg(test)]
mod tests;
