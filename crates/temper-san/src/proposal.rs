//! Move generators, with and without the Metropolis-Hastings correction.

use rand_core::Rng;

use crate::{Energy, LogProbability, TransactionalProblem};

/// A move together with the log-probabilities of proposing it and of proposing its reverse.
///
/// With `x` the current state and `y` the state after the move, the fields are
/// `ln q(y | x)` and `ln q(x | y)`. Probability *densities* are fine as long as both use the
/// same measure; only their difference enters the acceptance rule.
///
/// `L` is the log-probability type of the problem's energy, see
/// [`Energy::LogProbability`]: the energy type itself for floating-point energies, and
/// [`FixedLogProbability`](crate::FixedLogProbability) for integer energies.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Proposed<M, L> {
    /// The proposed move.
    pub mv: M,
    /// `ln q(y | x)`: log-probability of proposing this move from the current state.
    ///
    /// Must be finite or a finite density; negative infinity (for integer energies:
    /// [`FixedLogProbability::NEVER`](crate::FixedLogProbability::NEVER)) is rejected as
    /// contradictory.
    pub log_q_forward: L,
    /// `ln q(x | y)`: log-probability of proposing the way back from the resulting state.
    ///
    /// Negative infinity is valid and means the move can never be reversed; it is then never
    /// accepted.
    pub log_q_reverse: L,
}

impl<M, L: LogProbability> Proposed<M, L> {
    /// Wraps a move from a symmetric kernel, where both log-probabilities cancel.
    #[must_use]
    pub const fn symmetric(mv: M) -> Self {
        Self {
            mv,
            log_q_forward: L::SYMMETRIC,
            log_q_reverse: L::SYMMETRIC,
        }
    }
}

/// The log-probability type of the proposals for problem `P`.
pub type LogProbabilityOf<P> = <<P as TransactionalProblem>::Energy as Energy>::LogProbability;

/// The temperature type of the schedule for problem `P`.
pub type TemperatureOf<P> = <<P as TransactionalProblem>::Energy as Energy>::Temperature;

/// A symmetric move generator: proposing `y` from `x` is as likely as `x` from `y`.
///
/// Uniformly picking an element to change, or a pair to swap, is symmetric. Wrap the
/// implementation in [`Symmetric`] to hand it to the annealer.
///
/// If the kernel is *not* symmetric (for example because it favors moves that look
/// promising), plain Metropolis acceptance samples the wrong distribution. Implement
/// [`HastingsProposal`] instead.
pub trait Proposal<P: TransactionalProblem + ?Sized> {
    /// Draws one move for the current state of `problem`.
    ///
    /// All randomness must come from `rng`; that is what makes a run reproducible.
    fn propose<R: Rng + ?Sized>(&mut self, problem: &P, rng: &mut R) -> P::Move;

    /// Draws one move, knowing the temperature it will be decided at.
    ///
    /// This is the method the annealer calls. The default ignores the temperature and
    /// forwards to [`propose`](Self::propose). Override it for a kernel that adapts to the
    /// temperature, typically by shrinking its step size as the run cools: large jumps while
    /// almost everything is accepted, small corrections once only small changes survive.
    ///
    /// A kernel whose shape depends on the temperature stays symmetric as long as, at any
    /// one temperature, proposing `y` from `x` is as likely as `x` from `y`.
    ///
    /// # Examples
    ///
    /// A random walk on a line whose step width follows the temperature:
    ///
    /// ```
    /// use rand_core::Rng;
    /// use temper_san::{Evaluation, Proposal, ReversibleProblem};
    ///
    /// /// A position on a line; the energy is its distance from the origin.
    /// struct Walker(i32);
    ///
    /// impl ReversibleProblem for Walker {
    ///     type Move = i32;
    ///     type Undo = i32;
    ///     type Energy = f32;
    ///
    ///     fn energy(&self) -> f32 {
    ///         self.0.unsigned_abs() as f32
    ///     }
    ///
    ///     fn evaluate(&self, offset: &i32) -> Evaluation<f32> {
    ///         Evaluation::new((self.0 + offset).unsigned_abs() as f32 - self.energy())
    ///     }
    ///
    ///     fn apply(&mut self, offset: &i32, _delta: f32) -> i32 {
    ///         self.0 += offset;
    ///         -offset
    ///     }
    ///
    ///     fn undo(&mut self, offset: i32) {
    ///         self.0 += offset;
    ///     }
    /// }
    ///
    /// /// Steps left or right by up to the temperature, rounded up, and at least by one.
    /// struct Stride;
    ///
    /// impl Proposal<Walker> for Stride {
    ///     fn propose<R: Rng + ?Sized>(&mut self, walker: &Walker, rng: &mut R) -> i32 {
    ///         self.propose_at(walker, 1.0, rng)
    ///     }
    ///
    ///     fn propose_at<R: Rng + ?Sized>(
    ///         &mut self,
    ///         _walker: &Walker,
    ///         temperature: f32,
    ///         rng: &mut R,
    ///     ) -> i32 {
    ///         let reach = (temperature.max(1.0) as u32).min(1_000);
    ///         let distance = (rng.next_u32() % reach) as i32 + 1;
    ///
    ///         if rng.next_u32() & 1 == 0 { distance } else { -distance }
    ///     }
    /// }
    /// ```
    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> P::Move {
        let _ = temperature;

        self.propose(problem, rng)
    }
}

/// A move generator that reports its own proposal probabilities.
///
/// The annealer uses them for the Metropolis-Hastings acceptance rule, see
/// [`log_acceptance`](crate::log_acceptance).
pub trait HastingsProposal<P: TransactionalProblem + ?Sized> {
    /// Draws one move for the current state of `problem`, with its forward and reverse
    /// log-probabilities.
    ///
    /// All randomness must come from `rng`; that is what makes a run reproducible.
    fn propose<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        rng: &mut R,
    ) -> Proposed<P::Move, LogProbabilityOf<P>>;

    /// Draws one move with its log-probabilities, knowing the temperature it will be decided
    /// at.
    ///
    /// This is the method the annealer calls. The default ignores the temperature and
    /// forwards to [`propose`](Self::propose); see [`Proposal::propose_at`] for when to
    /// override it. The reported log-probabilities are those of the kernel at this
    /// temperature.
    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> Proposed<P::Move, LogProbabilityOf<P>> {
        let _ = temperature;

        self.propose(problem, rng)
    }
}

/// Adapts a symmetric [`Proposal`] to the [`HastingsProposal`] interface of the annealer.
///
/// Both log-probabilities are reported as [`LogProbability::SYMMETRIC`], which reduces
/// Metropolis-Hastings to the classic Metropolis rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Symmetric<Q>(pub Q);

impl<P, Q> HastingsProposal<P> for Symmetric<Q>
where
    P: TransactionalProblem + ?Sized,
    Q: Proposal<P>,
{
    fn propose<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        rng: &mut R,
    ) -> Proposed<P::Move, LogProbabilityOf<P>> {
        Proposed::symmetric(self.0.propose(problem, rng))
    }

    fn propose_at<R: Rng + ?Sized>(
        &mut self,
        problem: &P,
        temperature: TemperatureOf<P>,
        rng: &mut R,
    ) -> Proposed<P::Move, LogProbabilityOf<P>> {
        Proposed::symmetric(self.0.propose_at(problem, temperature, rng))
    }
}
