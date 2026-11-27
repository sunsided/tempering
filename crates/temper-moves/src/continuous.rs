//! Perturbing real coordinates: one at a time, or all of them at once.
//!
//! A [`Step`] says how far a move goes: a symmetric [`Kernel`] scaled by a step size,
//! which can shrink with the temperature as the run cools. Optional bounds reflect a step
//! back into the box, which keeps the kernel symmetric (clamping would not).

mod step;
mod temperature;

use rand_core::Rng;
use temper_san::{Error, Proposal, TransactionalProblem};

pub use step::{Kernel, Step};
pub use temperature::Temperature;

use crate::Float;
use crate::index::below;
use temper_san::TemperatureOf;

/// A problem whose state is, or contains, a point in real coordinates.
pub trait Point<F> {
    /// Returns the number of coordinates.
    fn dimension(&self) -> usize;

    /// Returns the value of coordinate `index`.
    ///
    /// # Panics
    ///
    /// May panic if `index` is not below [`dimension`](Self::dimension).
    fn coordinate(&self, index: usize) -> F;
}

/// Sets one coordinate to a new value, remembering the old one.
///
/// Storing both values instead of their difference makes [`inverse`](Self::inverse) exact
/// for floating-point coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nudge<F> {
    /// Index of the coordinate.
    pub index: usize,
    /// Its value before the move.
    pub from: F,
    /// Its value after the move.
    pub to: F,
}

impl<F: Copy> Nudge<F> {
    /// Applies the move.
    ///
    /// # Panics
    ///
    /// Panics if `index` lies outside `coordinates`.
    pub fn apply(&self, coordinates: &mut [F]) {
        coordinates[self.index] = self.to;
    }

    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        Self {
            index: self.index,
            from: self.to,
            to: self.from,
        }
    }
}

/// Sets all `D` coordinates to new values, remembering the old ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shift<F, const D: usize> {
    /// The coordinates before the move.
    pub from: [F; D],
    /// The coordinates after the move.
    pub to: [F; D],
}

impl<F: Copy, const D: usize> Shift<F, D> {
    /// Writes the new coordinates into the first `D` entries of `coordinates`.
    ///
    /// # Panics
    ///
    /// Panics if `coordinates` has fewer than `D` entries.
    pub fn apply(&self, coordinates: &mut [F]) {
        coordinates[..D].copy_from_slice(&self.to);
    }

    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        Self {
            from: self.to,
            to: self.from,
        }
    }
}

/// Where coordinates may go: anywhere, or into a box with reflecting walls.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Bounds<'b, F> {
    /// No limits.
    Unbounded,
    /// The same interval `[low, high]` for every coordinate.
    Box(F, F),
    /// One interval per coordinate, indexed like the coordinates.
    PerCoordinate(&'b [(F, F)]),
}

impl<F: Float> Bounds<'_, F> {
    /// Folds `value` back into the interval of coordinate `index` by reflection.
    fn reflect(&self, index: usize, value: F) -> F {
        let (low, high) = match *self {
            Self::Unbounded => return value,
            Self::Box(low, high) => (low, high),
            Self::PerCoordinate(intervals) => intervals[index],
        };

        reflect_into(value, low, high)
    }
}

/// Reflects `value` at the walls of `[low, high]` until it lies inside.
///
/// The reflection is periodic with period twice the width, which gives the same result as
/// bouncing off the walls any number of times. A degenerate interval yields `low`.
fn reflect_into<F: Float>(value: F, low: F, high: F) -> F {
    let width = high - low;

    if width.is_nan() || width <= F::ZERO {
        return low;
    }

    let period = F::TWO * width;
    let offset = value - low;
    let folded = offset - period * (offset / period).floor();
    let mirrored = if folded > width {
        period - folded
    } else {
        folded
    };

    low + mirrored
}

/// Checks a set of per-coordinate intervals for finite, ordered bounds.
fn check_intervals<F: Float>(intervals: &[(F, F)]) -> Result<(), Error> {
    let valid = intervals
        .iter()
        .all(|&(low, high)| low.is_finite() && high.is_finite() && low <= high);

    if valid {
        Ok(())
    } else {
        Err(Error::InvalidParameter)
    }
}

/// Proposes to perturb one uniformly chosen coordinate by a [`Step`].
///
/// Draws one word for the coordinate plus what the kernel draws. With per-coordinate
/// bounds, the bounds slice must have one interval per coordinate of the problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nudges<'b, F> {
    /// How far a perturbation goes.
    step: Step<F>,
    /// Where coordinates may go.
    bounds: Bounds<'b, F>,
}

impl<'b, F: Float> Nudges<'b, F> {
    /// Creates the generator without bounds.
    #[must_use]
    pub const fn new(step: Step<F>) -> Self {
        Self {
            step,
            bounds: Bounds::Unbounded,
        }
    }

    /// Reflects every coordinate into `[low, high]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if a bound is not finite or `low > high`.
    pub fn within(self, low: F, high: F) -> Result<Self, Error> {
        check_intervals(&[(low, high)])?;

        Ok(Self {
            bounds: Bounds::Box(low, high),
            ..self
        })
    }

    /// Reflects coordinate `i` into `intervals[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if a bound is not finite or an interval is
    /// reversed.
    pub fn within_each(self, intervals: &'b [(F, F)]) -> Result<Self, Error> {
        check_intervals(intervals)?;

        Ok(Self {
            bounds: Bounds::PerCoordinate(intervals),
            ..self
        })
    }

    /// Returns the step.
    #[must_use]
    pub const fn step(&self) -> &Step<F> {
        &self.step
    }

    /// Replaces the step, for example to adapt its scale between slices of a run.
    pub const fn set_step(&mut self, step: Step<F>) {
        self.step = step;
    }

    /// Draws one perturbation at a step of size `scale`.
    fn draw<P, R>(&self, problem: &P, scale: F, rng: &mut R) -> Nudge<F>
    where
        P: Point<F> + ?Sized,
        R: Rng + ?Sized,
    {
        let index = below(rng, problem.dimension());
        let from = problem.coordinate(index);
        let to = self
            .bounds
            .reflect(index, from + scale * self.step.kernel().sample(rng));

        Nudge { index, from, to }
    }
}

impl<P, F> Proposal<P> for Nudges<'_, F>
where
    F: Float,
    P: Point<F> + TransactionalProblem + ?Sized,
    P::Move: From<Nudge<F>>,
    TemperatureOf<P>: Temperature,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        self.draw(problem, self.step.scale(), rng).into()
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> P::Move {
        self.draw(problem, self.step.scale_at(temperature), rng)
            .into()
    }
}

/// Proposes to perturb all `D` coordinates at once, each by an independent [`Step`].
///
/// Draws what the kernel draws, `D` times. The problem must have at least `D`
/// coordinates; the first `D` are perturbed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shifts<'b, F, const D: usize> {
    /// How far a perturbation goes, per coordinate.
    step: Step<F>,
    /// Where coordinates may go.
    bounds: Bounds<'b, F>,
}

impl<'b, F: Float, const D: usize> Shifts<'b, F, D> {
    /// Creates the generator without bounds.
    #[must_use]
    pub const fn new(step: Step<F>) -> Self {
        Self {
            step,
            bounds: Bounds::Unbounded,
        }
    }

    /// Reflects every coordinate into `[low, high]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if a bound is not finite or `low > high`.
    pub fn within(self, low: F, high: F) -> Result<Self, Error> {
        check_intervals(&[(low, high)])?;

        Ok(Self {
            bounds: Bounds::Box(low, high),
            ..self
        })
    }

    /// Reflects coordinate `i` into `intervals[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `intervals` has fewer than `D` entries, a
    /// bound is not finite or an interval is reversed.
    pub fn within_each(self, intervals: &'b [(F, F)]) -> Result<Self, Error> {
        if intervals.len() < D {
            return Err(Error::InvalidParameter);
        }

        check_intervals(intervals)?;

        Ok(Self {
            bounds: Bounds::PerCoordinate(intervals),
            ..self
        })
    }

    /// Returns the step.
    #[must_use]
    pub const fn step(&self) -> &Step<F> {
        &self.step
    }

    /// Replaces the step, for example to adapt its scale between slices of a run.
    pub const fn set_step(&mut self, step: Step<F>) {
        self.step = step;
    }

    /// Draws one perturbation of all coordinates at a step of size `scale`.
    fn draw<P, R>(&self, problem: &P, scale: F, rng: &mut R) -> Shift<F, D>
    where
        P: Point<F> + ?Sized,
        R: Rng + ?Sized,
    {
        let from: [F; D] = core::array::from_fn(|index| problem.coordinate(index));
        let to = core::array::from_fn(|index| {
            let moved = from[index] + scale * self.step.kernel().sample(rng);

            self.bounds.reflect(index, moved)
        });

        Shift { from, to }
    }
}

impl<P, F, const D: usize> Proposal<P> for Shifts<'_, F, D>
where
    F: Float,
    P: Point<F> + TransactionalProblem + ?Sized,
    P::Move: From<Shift<F, D>>,
    TemperatureOf<P>: Temperature,
{
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move {
        self.draw(problem, self.step.scale(), rng).into()
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> P::Move {
        self.draw(problem, self.step.scale_at(temperature), rng)
            .into()
    }
}

#[cfg(test)]
mod tests {
    use super::reflect_into;

    /// Values inside stay, values outside bounce off the nearer wall, far values fold.
    #[test]
    fn reflection_folds_into_the_interval() {
        assert_eq!(reflect_into(0.5, 0.0, 1.0), 0.5);
        assert_eq!(reflect_into(1.25, 0.0, 1.0), 0.75);
        assert_eq!(reflect_into(-0.25, 0.0, 1.0), 0.25);
        assert_eq!(reflect_into(2.25, 0.0, 1.0), 0.25);
        assert_eq!(reflect_into(-1.75, 0.0, 1.0), 0.25);
        assert_eq!(reflect_into(3.0, 2.0, 2.0), 2.0);
    }
}
