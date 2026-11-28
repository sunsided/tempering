//! The optimization problem: a design, its analysis, and the apply-first trial protocol.

use temper_san::{Evaluation, Snapshot, TransactionalProblem};

use crate::Error;
use crate::analysis::{Response, Solver};
use crate::connectivity::defects;
use crate::design::{Design, Move};
use crate::layout::MEMBERS;
use crate::objective::{Terms, Weights};

/// One design's analysis and score.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Evaluated {
    /// Displacements and stresses under the deck loads. All zeros if the solve failed.
    response: Response,
    /// The unweighted terms of the objective.
    terms: Terms,
    /// The weighted sum of the terms; positive infinity if the solve failed.
    energy: f64,
}

impl Evaluated {
    /// The placeholder before the first evaluation.
    const BLANK: Self = Self {
        response: Response::ZERO,
        terms: Terms {
            mass: 0.0,
            compliance: 0.0,
            overstress: 0.0,
            defects: 0,
        },
        energy: 0.0,
    };
}

/// Finite element work done since a [`Bridge`] was created.
///
/// The counters include every analysis the bridge ran: trials that were committed, trials
/// that were rolled back, and trials the annealer began twice because the first attempt did
/// not fit its work budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Effort {
    /// Stiffness solves.
    pub solves: u64,
    /// Conjugate gradient iterations over all solves.
    pub iterations: u64,
    /// Applications of the stiffness operator over all solves.
    pub applications: u64,
}

/// A truss bridge as an annealing problem scored by a finite element solve.
///
/// The bridge owns the [`Design`] the annealer changes, the [`Response`] of that design to
/// the deck loads, and the [`Solver`] with its work memory. Nothing is allocated and the
/// design is never cloned to try a move.
///
/// # Why this problem is apply-first
///
/// The energy change of a move is the difference of two stiffness solves. The solver reads
/// the design it is given, so the move has to be *made* before it can be scored. The bridge
/// therefore implements [`TransactionalProblem`] directly:
///
/// ```mermaid
/// stateDiagram-v2
///     [*] --> Trying: begin: apply move, solve K u = f, score
///     Trying --> [*]: commit: candidate analysis becomes current
///     Trying --> [*]: rollback: apply the inverse move
/// ```
///
/// The analysis of the trial is written to a second buffer, so a rollback only has to undo
/// the design change: the current response was never touched.
///
/// # The energy is a function of the design
///
/// Every solve starts from zero displacements and all design variables are discrete. The
/// same design therefore yields the same energy to the last bit, whatever was evaluated
/// before. Deltas are exact differences of two such energies, rollbacks restore the state
/// exactly, and restoring a snapshot reproduces the energy it was taken at.
///
/// # Designs that cannot be solved
///
/// A design whose solve fails gets an energy of positive infinity, which the annealer never
/// accepts. With the residual stiffness of absent members (see
/// [`ABSENT_STIFFNESS_RATIO`](crate::truss::ABSENT_STIFFNESS_RATIO)) this is a safety net
/// and not a regular path: mechanisms are solved and come out as extremely compliant.
///
/// # Equality
///
/// Two bridges are equal if they hold the same design, weights and current analysis. The
/// scratch memory of the solver and the [`Effort`] counters are not compared, so
/// [`rollback_restores`](temper_san::contract::rollback_restores) checks what matters.
#[derive(Debug, Clone)]
pub struct Bridge {
    /// The design variables. Reflects an open trial between `begin` and its conclusion.
    design: Design,
    /// The weights of the objective.
    weights: Weights,
    /// Analysis and score of the committed design.
    current: Evaluated,
    /// Analysis and score of the design under trial; scratch otherwise.
    candidate: Evaluated,
    /// The stiffness solver and its work vectors.
    solver: Solver,
    /// Finite element work done so far.
    effort: Effort,
}

impl Bridge {
    /// Creates the bridge for `design` and analyzes it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotConverged`] or [`Error::Fem`] if the initial design cannot be
    /// solved.
    pub fn new(design: Design, weights: Weights) -> Result<Self, Error> {
        let mut bridge = Self {
            design,
            weights,
            current: Evaluated::BLANK,
            candidate: Evaluated::BLANK,
            solver: Solver::new()?,
            effort: Effort::default(),
        };

        bridge.evaluate_candidate()?;
        bridge.current = bridge.candidate;

        Ok(bridge)
    }

    /// Returns the design in its current state.
    #[must_use]
    pub const fn design(&self) -> &Design {
        &self.design
    }

    /// Returns the weights of the objective.
    #[must_use]
    pub const fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Returns displacements and stresses of the current design.
    #[must_use]
    pub const fn response(&self) -> &Response {
        &self.current.response
    }

    /// Returns the unweighted objective terms of the current design.
    #[must_use]
    pub const fn terms(&self) -> &Terms {
        &self.current.terms
    }

    /// Returns the finite element work done since the bridge was created.
    #[must_use]
    pub const fn effort(&self) -> &Effort {
        &self.effort
    }

    /// Analyzes the current design again from scratch and returns its energy.
    ///
    /// This is the oracle for the cached energy: both must agree bit for bit. The cache is
    /// left untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotConverged`] or [`Error::Fem`] if the solve fails.
    pub fn recomputed_energy(&mut self) -> Result<f64, Error> {
        self.evaluate_candidate()?;

        Ok(self.candidate.energy)
    }

    /// Analyzes and scores the design as it stands into the candidate buffer.
    ///
    /// On failure the candidate holds an energy of positive infinity and a zero response,
    /// and the error is returned for callers that care.
    fn evaluate_candidate(&mut self) -> Result<(), Error> {
        let Self {
            design,
            weights,
            candidate,
            solver,
            effort,
            ..
        } = self;

        let solved = solver.solve(design, &mut candidate.response);

        effort.solves += 1;
        effort.iterations += u64::from(candidate.response.iterations);
        effort.applications += candidate.response.applications;

        if let Err(error) = solved {
            *candidate = Evaluated {
                energy: f64::INFINITY,
                ..Evaluated::BLANK
            };

            return Err(error);
        }

        candidate.terms = Terms {
            mass: design.mass(),
            compliance: candidate.response.compliance,
            overstress: overstress(design, &candidate.response),
            defects: defects(design),
        };
        candidate.energy = candidate.terms.energy(weights);

        Ok(())
    }
}

/// Returns the summed relative excess of member stresses over their allowable values.
pub(crate) fn overstress(design: &Design, response: &Response) -> f64 {
    (0..MEMBERS)
        .filter_map(|member| {
            let profile = design.section(member).profile()?;
            let utilization = response.stress[member].abs() / profile.allowable_stress;

            Some((utilization - 1.0).max(0.0))
        })
        .sum()
}

impl PartialEq for Bridge {
    fn eq(&self, other: &Self) -> bool {
        self.design == other.design
            && self.weights == other.weights
            && self.current == other.current
    }
}

impl TransactionalProblem for Bridge {
    type Move = Move;

    /// The move that undoes the trial, or `None` if the trial changed nothing.
    type Trial = Option<Move>;

    type Energy = f64;

    fn energy(&self) -> f64 {
        self.current.energy
    }

    /// Makes the move, analyzes the result and reports the energy change.
    ///
    /// The work charged is the number of stiffness operator applications of the solve, so
    /// a [`Budget::WorkUnits`](temper_san::Budget::WorkUnits) limits finite element work
    /// directly. A move that changes nothing is free of analysis and costs one unit.
    fn begin(&mut self, mv: &Move) -> (Option<Move>, Evaluation<f64>) {
        let inverse = self.design.apply(mv);

        if inverse == *mv {
            return (None, Evaluation::new(0.0));
        }

        // A failed solve leaves an infinite candidate energy, which is the result we want.
        let _unsolvable = self.evaluate_candidate();
        let delta = self.candidate.energy - self.current.energy;
        let work = self.candidate.response.applications.max(1);

        (Some(inverse), Evaluation::with_work(delta, work))
    }

    fn commit(&mut self, _mv: &Move, trial: Option<Move>, _delta: f64) {
        if trial.is_some() {
            core::mem::swap(&mut self.current, &mut self.candidate);
        }
    }

    fn rollback(&mut self, trial: Option<Move>) {
        if let Some(inverse) = trial {
            self.design.apply(&inverse);
        }
    }
}

impl Snapshot for Bridge {
    type Snapshot = Design;

    fn snapshot_into(&self, out: &mut Design) {
        *out = self.design;
    }

    /// Adopts the saved design and analyzes it again.
    ///
    /// Because the energy is a function of the design, this reproduces the energy the
    /// snapshot was taken at exactly.
    fn restore_from(&mut self, snapshot: &Design) {
        self.design = *snapshot;

        // A design that was solved when the snapshot was taken is solved again.
        let _unsolvable = self.evaluate_candidate();
        core::mem::swap(&mut self.current, &mut self.candidate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Section;
    use crate::layout::node;

    /// Builds the bridge every run starts from.
    fn ground() -> Bridge {
        Bridge::new(Design::ground_structure(), Weights::default()).unwrap()
    }

    /// The ground structure is connected, within its stresses and solved once.
    #[test]
    fn ground_structure_is_sound() {
        let bridge = ground();

        assert!(bridge.terms().is_sound());
        assert_eq!(bridge.effort().solves, 1);
        assert!(bridge.energy().is_finite());
    }

    /// Beginning and rolling back a trial restores the bridge.
    #[test]
    fn rollback_leaves_no_trace() {
        let mut bridge = ground();
        let original = bridge.clone();
        let mv = Move::resection(0, Section::ABSENT).unwrap();

        let (trial, evaluation) = bridge.begin(&mv);
        assert!(evaluation.delta != 0.0 && evaluation.work_units > 1);
        bridge.rollback(trial);

        assert_eq!(bridge, original);
        assert_eq!(bridge.effort().solves, 2);
    }

    /// A committed trial changes the energy by exactly the reported delta.
    #[test]
    fn commit_adopts_the_trial() {
        let mut bridge = ground();
        let before = bridge.energy();
        let mv = Move::shift(node(3, 2), [0, 2]).unwrap();

        let (trial, evaluation) = bridge.begin(&mv);
        bridge.commit(&mv, trial, evaluation.delta);

        assert_eq!(bridge.design().offset(node(3, 2)), [0, 2]);
        assert_eq!(
            bridge.energy().to_bits(),
            (before + evaluation.delta).to_bits()
        );
        assert_eq!(
            bridge.recomputed_energy().unwrap().to_bits(),
            bridge.energy().to_bits()
        );
    }

    /// A move that changes nothing costs no solve.
    #[test]
    fn move_without_effect_skips_the_analysis() {
        let mut bridge = ground();
        let mv = Move::resection(4, Section::HEAVIEST).unwrap();

        let (trial, evaluation) = bridge.begin(&mv);
        bridge.commit(&mv, trial, evaluation.delta);

        assert_eq!(trial, None);
        assert_eq!(evaluation, Evaluation::new(0.0));
        assert_eq!(bridge.effort().solves, 1);
    }

    /// Overstress is positive exactly when a member exceeds its allowable stress.
    #[test]
    fn overstress_counts_the_excess_only() {
        let lightest = Section::from_code(1).unwrap();
        let bridge = Bridge::new(Design::uniform(lightest), Weights::default()).unwrap();
        let peak = (0..MEMBERS)
            .map(|member| bridge.response().stress[member].abs() / 110.0e6)
            .fold(0.0, f64::max);

        assert_eq!(bridge.terms().overstress > 0.0, peak > 1.0);
        assert!(ground().terms().overstress.abs() < 1e-12);
    }
}
