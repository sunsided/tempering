//! The static analysis: joint displacements and member stresses of one design under the
//! deck loads.

use femto::boundary::DofMask;
use femto::operator::Constrained;
use femto::solve::preconditioner::Jacobi;
use femto::solve::{ConjugateGradient, Criteria, Workspace};
use temper_san::StopReason;

use crate::Error;
use crate::design::Design;
use crate::layout::{DOFS, LOADS, MEMBERS, NODES, SUPPORTED};
use crate::truss::{Bar, Stiffness, bars_at};

/// Relative residual at which the stiffness solve stops.
pub const TOLERANCE: f64 = 1.0e-10;

/// Largest number of conjugate gradient iterations per solve.
///
/// In exact arithmetic the method ends after at most [`DOFS`] iterations. Rounding costs
/// more for the badly conditioned matrices of near-mechanisms, hence the factor.
pub const MAX_ITERATIONS: u32 = 8 * DOFS_U32;

/// [`DOFS`] as the integer type of iteration counts.
const DOFS_U32: u32 = {
    assert!(DOFS <= 1 << 16, "the layout is small");

    #[expect(
        clippy::cast_possible_truncation,
        reason = "the assertion above bounds the value far below u32::MAX"
    )]
    let dofs = DOFS as u32;

    dofs
};

/// How one design responds to the deck loads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Displacement of every joint in meters, as `[x0, y0, x1, y1, ..]`.
    pub displacement: [f64; DOFS],
    /// Axial stress of every member in pascals, positive in tension. Zero for absent
    /// members.
    pub stress: [f64; MEMBERS],
    /// Work of the loads on the displacements, in joules.
    pub compliance: f64,
    /// Conjugate gradient iterations the solve took.
    pub iterations: u32,
    /// Applications of the stiffness operator the solve took: one per iteration plus one
    /// for the initial residual.
    pub applications: u64,
}

impl Response {
    /// The response of a structure that has not been analyzed: all zeros.
    pub const ZERO: Self = Self {
        displacement: [0.0; DOFS],
        stress: [0.0; MEMBERS],
        compliance: 0.0,
        iterations: 0,
        applications: 0,
    };

    /// Returns the displacement of joint `node` in meters.
    ///
    /// # Panics
    ///
    /// Panics if `node` is not a joint of the layout.
    #[must_use]
    pub const fn displacement_of(&self, node: usize) -> [f64; 2] {
        [self.displacement[2 * node], self.displacement[2 * node + 1]]
    }

    /// Returns the largest joint displacement in meters, along either axis.
    #[must_use]
    pub fn peak_displacement(&self) -> f64 {
        self.displacement
            .iter()
            .fold(0.0, |peak, component| peak.max(component.abs()))
    }
}

/// What one stiffness solve cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SolveCost {
    /// Conjugate gradient iterations.
    pub iterations: u32,
    /// Applications of the stiffness operator: one per iteration plus one for the initial
    /// residual.
    pub applications: u64,
}

/// The linear solver of the example with all the memory it needs.
///
/// One `Solver` serves every evaluation of a run. It holds about 5 kB of bars and work vectors
/// and nothing on the heap.
///
/// ```mermaid
/// flowchart LR
///     D[Design] --> B[bars: direction, length, stiffness]
///     B --> K[Stiffness: matrix-free]
///     K --> C[Constrained: support mask]
///     C --> J[Jacobi]
///     C --> G[ConjugateGradient]
///     J --> G
///     G --> U[displacements]
///     U --> S[member stresses, compliance]
/// ```
#[derive(Debug, Clone)]
pub struct Solver {
    /// The conjugate gradient state machine, reset for every solve.
    cg: ConjugateGradient<f64>,
    /// The bars of the design being solved.
    bars: [Bar; MEMBERS],
    /// Storage of the Jacobi preconditioner.
    inverse_diagonal: [f64; DOFS],
    /// Work vectors of the conjugate gradient method and the scratch of the constrained
    /// operator: five of [`DOFS`] entries.
    buffer: [f64; 5 * DOFS],
}

impl Solver {
    /// Creates a solver.
    ///
    /// # Errors
    ///
    /// Does not fail for the criteria of this example; the signature passes on what
    /// [`ConjugateGradient::new`] reports for invalid ones.
    pub fn new() -> Result<Self, Error> {
        let criteria = Criteria::relative(TOLERANCE).with_max_iterations(MAX_ITERATIONS);

        Ok(Self {
            cg: ConjugateGradient::new(criteria)?,
            bars: [Bar::default(); MEMBERS],
            inverse_diagonal: [0.0; DOFS],
            buffer: [0.0; 5 * DOFS],
        })
    }

    /// Analyzes `design` and writes the result to `out`.
    ///
    /// The solve starts from zero displacements every time, so the response is a function
    /// of the design alone and does not depend on what was solved before.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotConverged`] if the solve hits [`MAX_ITERATIONS`], and
    /// [`Error::Fem`] for anything the solver reports. `out` holds unspecified values then.
    pub fn solve(&mut self, design: &Design, out: &mut Response) -> Result<(), Error> {
        self.solve_at(design, &design.positions(), out)
    }

    /// Analyzes the topology and sections of `design` with its joints at `positions`.
    ///
    /// [`solve`](Self::solve) is this with the positions of the design itself.
    ///
    /// # Errors
    ///
    /// The same as [`solve`](Self::solve).
    pub fn solve_at(
        &mut self,
        design: &Design,
        positions: &[[f64; 2]; NODES],
        out: &mut Response,
    ) -> Result<(), Error> {
        self.bars = bars_at(design, positions);

        let effort = self.solve_load(&LOADS, &mut out.displacement)?;
        out.iterations = effort.iterations;
        out.applications = effort.applications;

        self.recover_stresses(design, out);

        out.compliance = LOADS
            .iter()
            .zip(&out.displacement)
            .map(|(load, displacement)| load * displacement)
            .sum();

        Ok(())
    }

    /// The bars of the design solved last.
    #[must_use]
    pub const fn bars(&self) -> &[Bar; MEMBERS] {
        &self.bars
    }

    /// Solves `K x = load` for the bars of the design solved last, starting from zero, and
    /// returns what the solve cost.
    ///
    /// Supported degrees of freedom of `load` are ignored and come out as zero in `x`. An
    /// adjoint solve for a sensitivity is this with the derivative of the quantity of
    /// interest as the load.
    ///
    /// # Errors
    ///
    /// The same as [`solve`](Self::solve). `x` holds unspecified values then.
    pub fn solve_load(
        &mut self,
        load: &[f64; DOFS],
        x: &mut [f64; DOFS],
    ) -> Result<SolveCost, Error> {
        let mask = DofMask::new(&SUPPORTED);
        let operator = Constrained::new(Stiffness::new(&self.bars), mask)?;
        let jacobi = Jacobi::new(&operator, &mut self.inverse_diagonal)?;
        let mut workspace = Workspace::for_solve(&mut self.buffer, &operator, &jacobi)?;
        let rhs: [f64; DOFS] =
            core::array::from_fn(|dof| if SUPPORTED[dof] { 0.0 } else { load[dof] });

        self.cg.reset();
        x.fill(0.0);

        let stop = self.cg.solve(&operator, &jacobi, &rhs, x, &mut workspace)?;
        let cost = SolveCost {
            iterations: self.cg.stats().iterations,
            applications: self.cg.spent().work_units,
        };

        if stop == StopReason::Converged {
            Ok(cost)
        } else {
            Err(Error::NotConverged)
        }
    }

    /// Computes the axial stress of every present member from the displacements in `out`.
    fn recover_stresses(&self, design: &Design, out: &mut Response) {
        for (member, (bar, stress)) in self.bars.iter().zip(&mut out.stress).enumerate() {
            *stress = design.section(member).profile().map_or(0.0, |profile| {
                profile.youngs_modulus * bar.strain(&out.displacement)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use femto::operator::LinearOperator;

    use super::*;
    use crate::layout::{DECK_LOAD, PIN, ROLLER};
    use crate::truss::bars;

    /// Analyzes `design`.
    fn analyze(design: &Design) -> Response {
        let mut response = Response::ZERO;
        Solver::new().unwrap().solve(design, &mut response).unwrap();

        response
    }

    /// The solved displacements balance the loads, and the supports react with half each.
    #[test]
    fn supports_carry_the_whole_load() {
        let design = Design::ground_structure();
        let response = analyze(&design);
        let bars = bars(&design);
        let mut forces = [0.0; DOFS];
        Stiffness::new(&bars)
            .apply(&response.displacement, &mut forces, &mut [])
            .unwrap();

        // Internal forces balance the loads at every free degree of freedom.
        for dof in (0..DOFS).filter(|&dof| !SUPPORTED[dof]) {
            assert!((forces[dof] - LOADS[dof]).abs() < 1e-3, "dof {dof}");
        }

        // What is left at the supports are the reactions: half the load each, no thrust.
        assert!((forces[2 * PIN + 1] - 2.5 * DECK_LOAD).abs() < 1e-3);
        assert!((forces[2 * ROLLER + 1] - 2.5 * DECK_LOAD).abs() < 1e-3);
        assert!(forces[2 * PIN].abs() < 1e-3);
    }

    /// Compliance equals twice the strain energy stored in the bars.
    #[test]
    fn compliance_is_twice_the_strain_energy() {
        let design = Design::ground_structure();
        let response = analyze(&design);
        let strain_energy: f64 = bars(&design)
            .iter()
            .map(|bar| 0.5 * bar.stiffness * bar.elongation(&response.displacement).powi(2))
            .sum();

        assert!((response.compliance - 2.0 * strain_energy).abs() < 1e-6 * response.compliance);
    }

    /// A symmetric design under symmetric loads deflects symmetrically and downwards.
    #[test]
    fn symmetric_design_sags_symmetrically() {
        let response = analyze(&Design::ground_structure());

        for column in 0..crate::layout::COLUMNS {
            let left = response.displacement_of(crate::layout::node(column, 0))[1];
            let right = response
                .displacement_of(crate::layout::node(crate::layout::COLUMNS - 1 - column, 0))[1];

            assert!((left - right).abs() < 1e-9);
            assert!(left <= 0.0);
        }

        assert!(response.peak_displacement() < 0.01);
        assert_eq!(response.applications, u64::from(response.iterations) + 1);
    }
}
