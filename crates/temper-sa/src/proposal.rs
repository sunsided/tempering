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
/// [`Uncorrected`](crate::Uncorrected) for integer energies, which support symmetric kernels
/// only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposed<M, L> {
    /// The proposed move.
    pub mv: M,
    /// `ln q(y | x)`: log-probability of proposing this move from the current state.
    ///
    /// Must be finite or a finite density; negative infinity is rejected as contradictory.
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
}

/// Adapts a symmetric [`Proposal`] to the [`HastingsProposal`] interface of the annealer.
///
/// Both log-probabilities are reported as [`LogProbability::SYMMETRIC`], which reduces
/// Metropolis-Hastings to the classic Metropolis rule. For integer energies this is the only
/// kind of proposal there is.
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
}
