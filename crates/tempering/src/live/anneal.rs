//! [`AnnealSession`]: an annealer together with everything it is advanced with.

use crate::{
    Acceptance, Annealer, BestTracker, HastingsProposal, Schedule, TemperatureOf,
    TransactionalProblem,
};
use rand_core::Rng;
use tempering_core::{Budget, Error, Progress};

use crate::live::{Reading, Session, Telemetry};

/// An [`Annealer`] bundled with its problem, proposal and random number generator.
///
/// The annealer deliberately does not own these, so that a caller can inspect and change
/// them between slices. A frame driver wants the opposite: one value it can advance with a
/// budget. This type is that value, and [`parts`](Self::parts) and
/// [`parts_mut`](Self::parts_mut) give the pieces back when a renderer needs the problem or
/// an editor changes it.
///
/// If the problem is changed through [`parts_mut`](Self::parts_mut), call
/// [`resync`](Self::resync) before the next frame, exactly as with a bare annealer.
pub struct AnnealSession<P, S, B, A, Q, R>
where
    P: TransactionalProblem,
{
    /// The annealing state machine.
    annealer: Annealer<P, S, B, A>,
    /// The state being optimized; the annealer changes it in place.
    problem: P,
    /// The move generator.
    proposal: Q,
    /// The random number generator; the only source of randomness of the run.
    rng: R,
}

impl<P, S, B, A, Q, R> AnnealSession<P, S, B, A, Q, R>
where
    P: TransactionalProblem,
{
    /// Bundles an annealer with the problem it was created for, a proposal and a generator.
    ///
    /// `annealer` must have been created from `problem` (or a problem with the same energy),
    /// as its tracked energy is that of the problem.
    #[must_use]
    pub const fn new(annealer: Annealer<P, S, B, A>, problem: P, proposal: Q, rng: R) -> Self {
        Self {
            annealer,
            problem,
            proposal,
            rng,
        }
    }

    /// Returns the annealer, for its state, temperature and best-state tracker.
    #[must_use]
    pub const fn annealer(&self) -> &Annealer<P, S, B, A> {
        &self.annealer
    }

    /// Returns the problem in its current state.
    #[must_use]
    pub const fn problem(&self) -> &P {
        &self.problem
    }

    /// Returns all four parts.
    #[must_use]
    pub const fn parts(&self) -> (&Annealer<P, S, B, A>, &P, &Q, &R) {
        (&self.annealer, &self.problem, &self.proposal, &self.rng)
    }

    /// Returns all four parts mutably.
    ///
    /// Changing the problem invalidates the energy the annealer tracks; call
    /// [`resync`](Self::resync) afterwards.
    pub const fn parts_mut(&mut self) -> (&mut Annealer<P, S, B, A>, &mut P, &mut Q, &mut R) {
        (
            &mut self.annealer,
            &mut self.problem,
            &mut self.proposal,
            &mut self.rng,
        )
    }

    /// Takes the session apart.
    #[must_use]
    pub fn into_parts(self) -> (Annealer<P, S, B, A>, P, Q, R) {
        (self.annealer, self.problem, self.proposal, self.rng)
    }
}

impl<P, S, B, A, Q, R> AnnealSession<P, S, B, A, Q, R>
where
    P: TransactionalProblem,
    S: Schedule<TemperatureOf<P>>,
    B: BestTracker<P>,
    A: Acceptance<P::Energy>,
{
    /// Re-reads the energy after the problem was changed through
    /// [`parts_mut`](Self::parts_mut), see [`Annealer::resync`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteEnergy`] if the energy is NaN.
    pub fn resync(&mut self) -> Result<(), Error> {
        self.annealer.resync(&self.problem)
    }
}

impl<P, S, B, A, Q, R> Session for AnnealSession<P, S, B, A, Q, R>
where
    P: TransactionalProblem,
    P::Energy: Reading,
    TemperatureOf<P>: Reading,
    S: Schedule<TemperatureOf<P>>,
    B: BestTracker<P>,
    A: Acceptance<P::Energy>,
    Q: HastingsProposal<P>,
    R: Rng,
{
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        self.annealer
            .advance(&mut self.problem, &mut self.proposal, &mut self.rng, budget)
    }

    fn telemetry(&self) -> Telemetry {
        let state = self.annealer.state();

        Telemetry {
            step: state.step,
            energy: state.energy.reading(),
            best_energy: state.best_energy.reading(),
            temperature: Some(self.annealer.temperature().reading()),
            accepted: state.stats.accepted,
            rejected: state.stats.rejected,
            solver_iterations: 0,
            complete: self.annealer.is_complete(),
        }
    }
}
