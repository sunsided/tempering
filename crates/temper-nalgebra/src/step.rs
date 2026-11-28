//! Symmetric random displacements of a vector.

use nalgebra::{SVector, Scalar};
use rand_core::Rng;
use temper_san::{Error, Proposal, Real, ReversibleProblem};

/// Number of equally likely offsets [`unit_offset`] chooses from: 2^23.
const OFFSETS: u32 = 1 << 23;

/// Draws a number uniformly from a grid of 2^23 points that is symmetric about zero and
/// spans the open interval `(-1, 1)`.
///
/// The points are the odd multiples of 2^-23. A value and its negative are equally likely,
/// and zero is never drawn: both properties make the displacements built from it exactly
/// symmetric, in `f32` as well as in `f64`.
///
/// Consumes exactly one `next_u32` from `rng`.
fn unit_offset<S: Real, R: Rng + ?Sized>(rng: &mut R) -> S {
    let odd = 2 * u64::from(rng.next_u32() % OFFSETS) + 1;
    let half = S::from_count(u64::from(OFFSETS));

    // Both operands are integers below 2^24 and the divisor is a power of two: exact.
    (S::from_count(odd) - half) / half
}

/// Checks that the half-width of a step is a positive, finite number.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] otherwise.
fn ensure_radius<S: Real>(radius: S) -> Result<S, Error> {
    if radius.is_finite() && radius > S::ZERO {
        Ok(radius)
    } else {
        Err(Error::InvalidParameter)
    }
}

/// Displaces every coordinate at once, each uniformly within `±radius`.
///
/// The displacement is uniform in a box centered on the current position, so proposing `y`
/// from `x` is exactly as likely as `x` from `y`: wrap it in
/// [`Symmetric`](temper_san::Symmetric). It suits smooth objectives in a few dimensions. In
/// many dimensions most of a box lies far from its center and acceptance rates collapse;
/// prefer [`AxisStep`] there.
///
/// The radius is fixed. A good value yields an acceptance rate between a fifth and a half
/// at the temperatures that matter; see
/// [`Annealer::state`](temper_san::Annealer::state) for the counters.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use temper_nalgebra::{BoxStep, Continuous};
/// use temper_san::Proposal;
/// use temper_san::rng::SplitMix64;
///
/// let problem = Continuous::new(|p: &Vector2<f64>| p.norm(), Vector2::zeros());
/// let mut step = BoxStep::new(0.25)?;
///
/// let displacement = step.propose(&problem, &mut SplitMix64::new(1));
///
/// assert!(displacement.amax() < 0.25);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxStep<S> {
    /// Half the side of the box. Positive and finite.
    radius: S,
}

impl<S: Real> BoxStep<S> {
    /// Creates the generator with the given half-width, in the units of the coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `radius` is not a positive, finite number.
    pub fn new(radius: S) -> Result<Self, Error> {
        Ok(Self {
            radius: ensure_radius(radius)?,
        })
    }

    /// Half the side of the box.
    pub const fn radius(&self) -> S {
        self.radius
    }
}

impl<P, S, const N: usize> Proposal<P> for BoxStep<S>
where
    P: ReversibleProblem<Move = SVector<S, N>>,
    S: Real + Scalar,
{
    /// Consumes `N` draws of `next_u32`, one per coordinate, first coordinate first.
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &P, rng: &mut R) -> SVector<S, N> {
        SVector::from_fn(|_, _| self.radius * unit_offset(rng))
    }
}

/// Displaces one uniformly chosen coordinate, uniformly within `±radius`.
///
/// The classic coordinate move of continuous annealing: a small change that is likely to be
/// accepted whatever the dimension. It is symmetric; wrap it in
/// [`Symmetric`](temper_san::Symmetric).
///
/// # Examples
///
/// ```
/// use nalgebra::Vector4;
/// use temper_nalgebra::{AxisStep, Continuous};
/// use temper_san::Proposal;
/// use temper_san::rng::SplitMix64;
///
/// let problem = Continuous::new(|p: &Vector4<f32>| p.sum(), Vector4::zeros());
/// let mut step = AxisStep::new(2.0)?;
///
/// let displacement = step.propose(&problem, &mut SplitMix64::new(1));
///
/// assert_eq!(displacement.iter().filter(|&&offset| offset != 0.0).count(), 1);
/// # Ok::<(), temper_san::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisStep<S> {
    /// The largest distance a coordinate moves. Positive and finite.
    radius: S,
}

impl<S: Real> AxisStep<S> {
    /// Creates the generator with the given half-width, in the units of the coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if `radius` is not a positive, finite number.
    pub fn new(radius: S) -> Result<Self, Error> {
        Ok(Self {
            radius: ensure_radius(radius)?,
        })
    }

    /// The largest distance a coordinate moves.
    pub const fn radius(&self) -> S {
        self.radius
    }
}

/// Picks one of `count` coordinates, each with a probability within 2^-32 of `1 / count`.
///
/// Consumes exactly one `next_u32` from `rng`.
///
/// # Panics
///
/// Panics if `count` is zero or does not fit `u32`: a vector without coordinates cannot be
/// displaced.
fn pick_axis<R: Rng + ?Sized>(count: usize, rng: &mut R) -> usize {
    let count = u32::try_from(count).expect("a statically sized vector has fewer than 2^32 rows");
    assert!(
        count > 0,
        "a vector without coordinates has no axis to step along"
    );
    let scaled = (u64::from(rng.next_u32()) * u64::from(count)) >> 32;

    usize::try_from(scaled).expect("the product shifted by 32 bits is below `count`")
}

impl<P, S, const N: usize> Proposal<P> for AxisStep<S>
where
    P: ReversibleProblem<Move = SVector<S, N>>,
    S: Real + Scalar,
{
    /// Consumes two draws of `next_u32`: the coordinate, then its offset.
    ///
    /// # Panics
    ///
    /// Panics if `N` is zero.
    fn propose<R: Rng + ?Sized>(&mut self, _problem: &P, rng: &mut R) -> SVector<S, N> {
        let axis = pick_axis(N, rng);
        let offset = self.radius * unit_offset(rng);

        SVector::from_fn(|row, _| if row == axis { offset } else { S::ZERO })
    }
}
