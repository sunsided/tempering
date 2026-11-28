//! A point in `Rᴺ` and the function to minimize over it, as an annealing problem.

use core::fmt;

use crate::{Energy, Evaluation, ReversibleProblem, Snapshot};
use nalgebra::{ClosedAddAssign, SVector, Scalar};

/// A statically sized vector together with the objective to minimize over it.
///
/// The move of the problem is a displacement: applying `d` at the position `x` leads to
/// `x + d`. [`BoxStep`](crate::nalgebra::BoxStep) and [`AxisStep`](crate::nalgebra::AxisStep) generate such
/// displacements.
///
/// The value of the objective at the current position is cached, so
/// [`energy`](ReversibleProblem::energy) is free. An accepted move adds the evaluated
/// change to the cache instead of evaluating the objective a second time; over a long run
/// the cache therefore accumulates rounding errors of the order of the accepted changes.
/// Call [`refresh`](Self::refresh), or let
/// [`Annealer::with_resync_interval`](crate::Annealer::with_resync_interval) and
/// [`Annealer::resync`](crate::Annealer::resync) handle it, where that matters.
///
/// An objective that returns NaN is reported by the annealer as
/// [`Error::NonFiniteEnergy`](crate::Error::NonFiniteEnergy). Return positive infinity
/// for positions that are forbidden, such as points outside a feasible region: such moves
/// are never accepted.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use temper_san::nalgebra::Continuous;
/// use temper_san::ReversibleProblem;
///
/// let mut problem = Continuous::new(|p: &Vector3<f32>| p.norm_squared(), Vector3::new(1.0, 2.0, 2.0));
/// assert_eq!(problem.energy(), 9.0);
///
/// let step = Vector3::new(-1.0, 0.0, 0.0);
/// let delta = problem.evaluate(&step).delta;
/// let undo = problem.apply(&step, delta);
/// assert_eq!((delta, problem.energy()), (-1.0, 8.0));
///
/// problem.undo(undo);
/// assert_eq!(problem.position(), &Vector3::new(1.0, 2.0, 2.0));
/// ```
#[derive(Clone)]
pub struct Continuous<F, S, const N: usize> {
    /// The current position.
    position: SVector<S, N>,
    /// The function to minimize.
    objective: F,
    /// The objective at `position`, up to the rounding of accumulated deltas.
    energy: S,
}

/// What [`Continuous`] remembers to revert one move exactly: the state before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Restore<S, const N: usize> {
    /// The position before the move.
    position: SVector<S, N>,
    /// The cached objective before the move.
    energy: S,
}

impl<F, S, const N: usize> Continuous<F, S, N>
where
    F: Fn(&SVector<S, N>) -> S,
    S: Scalar + Copy,
{
    /// Creates the problem at `start` and evaluates the objective there once.
    pub fn new(objective: F, start: SVector<S, N>) -> Self {
        let energy = objective(&start);

        Self {
            position: start,
            objective,
            energy,
        }
    }

    /// The current position.
    pub const fn position(&self) -> &SVector<S, N> {
        &self.position
    }

    /// Consumes the problem and returns the current position.
    pub fn into_position(self) -> SVector<S, N> {
        self.position
    }

    /// Moves to `position` and evaluates the objective there.
    ///
    /// Call [`Annealer::resync`](crate::Annealer::resync) afterwards if an annealer is
    /// tracking this problem.
    pub fn set_position(&mut self, position: SVector<S, N>) {
        self.position = position;
        self.refresh();
    }

    /// Replaces the cached objective value by a fresh evaluation at the current position.
    pub fn refresh(&mut self) {
        self.energy = (self.objective)(&self.position);
    }
}

impl<F, S: Scalar + fmt::Debug, const N: usize> fmt::Debug for Continuous<F, S, N> {
    /// Shows the position and the cached value; the objective is usually a closure.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Continuous")
            .field("position", &self.position)
            .field("energy", &self.energy)
            .finish_non_exhaustive()
    }
}

impl<F, S, const N: usize> ReversibleProblem for Continuous<F, S, N>
where
    F: Fn(&SVector<S, N>) -> S,
    S: Energy + Scalar + ClosedAddAssign,
{
    /// A displacement added to the position.
    type Move = SVector<S, N>;
    type Undo = Restore<S, N>;
    type Energy = S;

    fn energy(&self) -> S {
        self.energy
    }

    /// Evaluates the objective once, at the displaced position.
    fn evaluate(&self, displacement: &SVector<S, N>) -> Evaluation<S> {
        let moved = self.position + displacement;

        Evaluation::new((self.objective)(&moved) - self.energy)
    }

    fn apply(&mut self, displacement: &SVector<S, N>, delta: S) -> Restore<S, N> {
        let restore = Restore {
            position: self.position,
            energy: self.energy,
        };

        self.position += displacement;
        self.energy += delta;

        restore
    }

    fn undo(&mut self, restore: Restore<S, N>) {
        self.position = restore.position;
        self.energy = restore.energy;
    }
}

impl<F, S, const N: usize> Snapshot for Continuous<F, S, N>
where
    F: Fn(&SVector<S, N>) -> S,
    S: Scalar + Copy,
{
    /// The position; the objective value is recomputed on restore.
    type Snapshot = SVector<S, N>;

    fn snapshot_into(&self, out: &mut SVector<S, N>) {
        *out = self.position;
    }

    fn restore_from(&mut self, snapshot: &SVector<S, N>) {
        self.set_position(*snapshot);
    }
}
