//! Gradient refinement of the joint positions of an annealed design.
//!
//! Annealing moves a joint in steps of [`NODE_STEP`], a quarter of a meter, and at the low
//! temperatures of the end of a run it rarely moves one at all: nearly every step it tries
//! makes the design worse. With the topology and the sections frozen, though, the energy is
//! a smooth function of the joint positions almost everywhere, and its gradient costs one
//! stiffness solve, plus a second one while a member is overstressed. Budgeted L-BFGS from
//! `tempering_core::gradient` then settles the joints between the steps of the grid:
//!
//! ```mermaid
//! flowchart LR
//!     A[anneal: topology, sections, joints on the step grid] --> B[best design]
//!     B --> G[Geometry: sections frozen, joint positions continuous]
//!     G --> L[Lbfgs inside the joint boxes]
//!     L --> R[Refined: terms, positions, stiffness work]
//! ```
//!
//! # The gradient
//!
//! The energy is `mass + w_c C + w_s sum max(0, |sigma| / allowable - 1)` with the
//! connectivity term constant. For a bar from joint `a` to joint `b` with offset
//! `d = x_b - x_a`, length `L` and rigidity `EA`:
//!
//! - mass: `rho A L`, so `d mass / d x_b = rho A d / L`.
//! - compliance `C = f . u` with `K u = f` is self-adjoint: `dC/dp = -u^T (dK/dp) u`, and
//!   the bar's share of `u^T K u` is `EA (du . d)^2 / L^3` for the relative displacement
//!   `du = u_b - u_a`.
//! - stress `sigma = E (du . d) / L^2` depends on the positions directly and through `u`.
//!   The penalty's gradient takes one adjoint solve `K lambda = d penalty / d u`, then
//!   `d penalty / dp = partial penalty / partial p - lambda^T (dK/dp) u`.
//!
//! Absent members keep their residual stiffness in `K`, so they contribute to the
//! compliance gradient like any other bar. The stress penalty has a kink where a member
//! reaches its allowable stress; the gradient there is the one from below. L-BFGS only
//! accepts steps that lower the energy, so the kink can slow it down but not make it worse.
//!
//! The joints stay inside the same boxes the annealer uses, `MAX_OFFSET` steps around
//! their grid positions, so no member can degenerate.

use core::cell::Cell;

use femto::Scalar;
use tempering::{Budget, StopReason};
use tempering_core::gradient::{Bounds, Differentiable, LbfgsConfig, Parameterized, Refinement};

use crate::Error;
use crate::analysis::{Response, Solver};
use crate::bridge::{Effort, overstress};
use crate::connectivity::defects;
use crate::design::{Design, grid_position};
use crate::layout::{COLUMNS, DOFS, MAX_OFFSET, MEMBER_NODES, MOVABLE, NODE_STEP, NODES};
use crate::objective::{Terms, Weights};
use crate::truss::Bar;

/// Number of refined parameters: both coordinates of every movable joint.
pub const PARAMETERS: usize = 2 * MOVABLE;

/// Curvature pairs L-BFGS keeps.
const MEMORY: usize = 8;

/// Workspace entries of the refinement: the parameters plus what L-BFGS with [`MEMORY`]
/// pairs needs, `(4 + 2 m) n + 2 m`.
const WORKSPACE: usize = PARAMETERS + (4 + 2 * MEMORY) * PARAMETERS + 2 * MEMORY;

/// Largest distance a joint may move from its grid position along each axis, in meters.
const REACH: f64 = MAX_OFFSET as f64 * NODE_STEP;

/// The parameters of a refinement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Evaluations of energy and gradient the refinement may spend.
    pub evaluations: u32,
    /// The refinement stops when no joint coordinate has a projected gradient above this,
    /// in kilograms per meter.
    pub tolerance: f64,
    /// Length of the first trial step along steepest descent, in meters.
    pub initial_step: f64,
}

impl Default for Settings {
    /// Up to 100 evaluations, a tolerance of 0.01 kg/m and a first step of 5 cm.
    fn default() -> Self {
        Self {
            evaluations: 100,
            tolerance: 1.0e-2,
            initial_step: 0.05,
        }
    }
}

/// What a refinement achieved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Refined {
    /// Objective terms of the annealed design.
    pub before: Terms,
    /// Energy of the annealed design, in kilograms.
    pub before_energy: f64,
    /// Objective terms with the refined joint positions.
    pub after: Terms,
    /// Energy with the refined joint positions.
    pub after_energy: f64,
    /// The refined position of every joint, in meters.
    pub positions: [[f64; 2]; NODES],
    /// Displacements and stresses with the refined positions.
    pub response: Response,
    /// Accepted L-BFGS steps.
    pub iterations: u32,
    /// Evaluations of energy and gradient.
    pub evaluations: u32,
    /// Largest projected gradient entry at the end, in kilograms per meter.
    pub gradient: f64,
    /// Stiffness solves, conjugate gradient iterations and operator applications the
    /// refinement spent, adjoint solves included. `applications` is in the same work units
    /// as [`Budget::WorkUnits`] during annealing.
    pub effort: Effort,
    /// Why L-BFGS stopped: converged, or out of evaluations.
    pub stop: StopReason,
}

/// Refines the joint positions of `design` under `weights`, with its topology and
/// sections frozen.
///
/// # Errors
///
/// Returns [`Error::NotConverged`] or [`Error::Fem`] if `design` itself cannot be solved,
/// and [`Error::Refine`] if L-BFGS reports an error, which for a sound design does not
/// happen.
pub fn refine(design: &Design, weights: &Weights, settings: &Settings) -> Result<Refined, Error> {
    let mut geometry = Geometry::new(*design, *weights);
    let (before, before_energy, _) = geometry.evaluate(&design.positions())?;

    let [lower, upper] = joint_boxes(design);
    let bounds = Bounds::new(&lower, &upper)?;
    let config = LbfgsConfig {
        memory: MEMORY,
        initial_step: settings.initial_step,
        ..LbfgsConfig::new(settings.tolerance)
    };
    let mut refinement = Refinement::new(config)?;
    let mut workspace = [0.0; WORKSPACE];
    debug_assert_eq!(refinement.workspace_len(&geometry), WORKSPACE);

    let progress = refinement.advance_bounded(
        &mut geometry,
        &bounds,
        &mut workspace,
        &mut Budget::Evaluations(settings.evaluations),
    )?;

    let stats = *refinement.stats();

    if !progress.is_finished() {
        refinement.write_current(&mut geometry, &mut workspace)?;
    }

    let effort = geometry.effort();
    let (after, after_energy, response) = geometry.evaluate(&geometry.positions)?;

    Ok(Refined {
        before,
        before_energy,
        after,
        after_energy,
        positions: geometry.positions,
        response,
        iterations: stats.iterations,
        evaluations: stats.evaluations,
        gradient: stats.gradient,
        effort,
        stop: progress.stop,
    })
}

/// The lower and upper bounds of the parameters: the annealer's box around the grid
/// position for every joint a present member touches, and the joint's current position
/// for every other one.
///
/// A joint without a member only feels the residual stiffness of absent members, which
/// makes its slope and curvature ten thousand times smaller than everyone else's. Moving
/// it changes nothing that matters and ruins the conditioning, so it stays put.
fn joint_boxes(design: &Design) -> [[f64; PARAMETERS]; 2] {
    let mut used = [false; NODES];

    for (member, ends) in MEMBER_NODES.iter().enumerate() {
        if design.section(member).is_present() {
            for &node in ends {
                used[node] = true;
            }
        }
    }

    let bound = |reach: f64| -> [f64; PARAMETERS] {
        core::array::from_fn(|index| {
            let node = COLUMNS + index / 2;
            let axis = index % 2;

            if used[node] {
                grid_position(node)[axis] + reach
            } else {
                design.position(node)[axis]
            }
        })
    };

    [bound(-REACH), bound(REACH)]
}

/// The energy of a design as a function of its movable joint positions.
///
/// Topology and sections come from the design and stay fixed; the deck joints stay where
/// the design has them. The parameter vector is `(x, y)` of every joint above the deck in
/// joint order, which are the joints from [`COLUMNS`] on.
///
/// Every evaluation runs its own stiffness solve on the stack: [`Differentiable`] evaluates
/// through `&self`, and a [`Solver`] is cheap to set up next to the solve itself. The work
/// is counted in a [`Cell`].
#[derive(Debug, Clone)]
pub struct Geometry {
    /// Topology and sections, and the deck joints.
    design: Design,
    /// The weights of the objective.
    weights: Weights,
    /// Connectivity defects of the design, which positions do not change.
    defects: u32,
    /// The joint positions as last written by [`Parameterized::write_parameters`].
    positions: [[f64; 2]; NODES],
    /// Stiffness work of every evaluation so far.
    effort: Cell<Effort>,
}

impl Geometry {
    /// The energy of `design` as a function of its joint positions, starting where the
    /// design puts them.
    #[must_use]
    pub fn new(design: Design, weights: Weights) -> Self {
        Self {
            defects: defects(&design),
            positions: design.positions(),
            design,
            weights,
            effort: Cell::new(Effort::default()),
        }
    }

    /// The current joint positions, in meters.
    #[must_use]
    pub const fn positions(&self) -> &[[f64; 2]; NODES] {
        &self.positions
    }

    /// Stiffness work of every evaluation so far.
    #[must_use]
    pub fn effort(&self) -> Effort {
        self.effort.get()
    }

    /// Analyzes the design with its joints at `positions` and returns the terms, the
    /// energy and the response.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotConverged`] or [`Error::Fem`] if the solve fails.
    pub fn evaluate(&self, positions: &[[f64; 2]; NODES]) -> Result<(Terms, f64, Response), Error> {
        let mut solver = Solver::new()?;
        let mut response = Response::ZERO;
        let terms = self.analyze(&mut solver, positions, &mut response)?;

        Ok((terms, terms.energy(&self.weights), response))
    }

    /// Solves the design at `positions` with `solver` and scores it.
    fn analyze(
        &self,
        solver: &mut Solver,
        positions: &[[f64; 2]; NODES],
        response: &mut Response,
    ) -> Result<Terms, Error> {
        let outcome = solver.solve_at(&self.design, positions, response);
        self.count(1, response.iterations, response.applications);
        outcome?;

        let mass = solver
            .bars()
            .iter()
            .enumerate()
            .filter_map(|(member, bar)| {
                let profile = self.design.section(member).profile()?;

                Some(profile.linear_density() * bar.length)
            })
            .sum();

        Ok(Terms {
            mass,
            compliance: response.compliance,
            overstress: overstress(&self.design, response),
            defects: self.defects,
        })
    }

    /// Adds a solve to the work counter.
    fn count(&self, solves: u64, iterations: u32, applications: u64) {
        let mut effort = self.effort.get();
        effort.solves += solves;
        effort.iterations += u64::from(iterations);
        effort.applications += applications;
        self.effort.set(effort);
    }

    /// The joint positions with the movable joints at `x`.
    fn positions_from(&self, x: &[f64]) -> [[f64; 2]; NODES] {
        let mut positions = self.positions;

        for (position, pair) in positions[COLUMNS..].iter_mut().zip(x.chunks_exact(2)) {
            *position = [pair[0], pair[1]];
        }

        positions
    }

    /// Writes the energy gradient with respect to every joint position into `joints`,
    /// given the solved `response` and the bars in `solver`. Runs the adjoint solve of the
    /// stress penalty if any member is overstressed.
    fn joint_gradient(
        &self,
        solver: &mut Solver,
        response: &Response,
        joints: &mut [[f64; 2]; NODES],
    ) -> Result<(), Error> {
        let bars = *solver.bars();
        let u = &response.displacement;
        let mut adjoint_load = [0.0; DOFS];
        let mut overstressed = false;

        for (member, bar) in bars.iter().enumerate() {
            let offset = span(bar);
            let relative = relative(bar, u);

            // Compliance: -w_c u^T dK u.
            let slope = bilinear_slope(bar.rigidity(), offset, relative, relative);
            add(joints, bar, scaled(-self.weights.compliance, slope));

            let Some(profile) = self.design.section(member).profile() else {
                continue;
            };

            // Mass: rho A d / L.
            let unit = scaled(1.0 / bar.length, offset);
            add(joints, bar, scaled(profile.linear_density(), unit));

            // Stress penalty, the part at fixed displacements and the load of the adjoint.
            let stress = response.stress[member];

            if stress.abs() > profile.allowable_stress {
                let coefficient = self.weights.stress * stress.signum() / profile.allowable_stress;
                let l2 = bar.length * bar.length;
                let along = dot(relative, offset);
                let explicit = [
                    profile.youngs_modulus
                        * (relative[0] / l2 - 2.0 * along * offset[0] / (l2 * l2)),
                    profile.youngs_modulus
                        * (relative[1] / l2 - 2.0 * along * offset[1] / (l2 * l2)),
                ];
                add(joints, bar, scaled(coefficient, explicit));

                let pull = scaled(coefficient * profile.youngs_modulus / l2, offset);
                let [a, b] = bar.ends;

                for axis in 0..2 {
                    adjoint_load[2 * b + axis] += pull[axis];
                    adjoint_load[2 * a + axis] -= pull[axis];
                }

                overstressed = true;
            }
        }

        if !overstressed {
            return Ok(());
        }

        let mut lambda = [0.0; DOFS];
        let cost = solver.solve_load(&adjoint_load, &mut lambda);

        if let Ok(cost) = cost {
            self.count(1, cost.iterations, cost.applications);
        }

        cost?;

        // The implicit part through the displacements: -lambda^T dK u.
        for bar in &bars {
            let slope = bilinear_slope(
                bar.rigidity(),
                span(bar),
                relative(bar, &lambda),
                relative(bar, u),
            );
            add(joints, bar, scaled(-1.0, slope));
        }

        Ok(())
    }
}

/// The offset `x_b - x_a` of a bar, from its direction and length.
fn span(bar: &Bar) -> [f64; 2] {
    scaled(bar.length, bar.direction)
}

/// The relative displacement `u_b - u_a` of the ends of `bar` under the field `u`.
fn relative(bar: &Bar, u: &[f64; DOFS]) -> [f64; 2] {
    let [a, b] = bar.ends;

    [u[2 * b] - u[2 * a], u[2 * b + 1] - u[2 * a + 1]]
}

/// The derivative with respect to the bar offset `d` of `EA (p . d)(q . d) / L^3`, the
/// bar's share of `p^T K q` for relative displacements `p` and `q`.
fn bilinear_slope(rigidity: f64, d: [f64; 2], p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
    let l2 = dot(d, d);
    let l3 = l2 * Scalar::sqrt(l2);
    let (pd, qd) = (dot(p, d), dot(q, d));

    core::array::from_fn(|axis| {
        rigidity * ((pd * q[axis] + qd * p[axis]) / l3 - 3.0 * pd * qd * d[axis] / (l3 * l2))
    })
}

/// Adds the derivative `slope` with respect to a bar's offset to the joint gradients of
/// its ends: `+slope` at the second joint, `-slope` at the first.
fn add(joints: &mut [[f64; 2]; NODES], bar: &Bar, slope: [f64; 2]) {
    let [a, b] = bar.ends;

    for axis in 0..2 {
        joints[b][axis] += slope[axis];
        joints[a][axis] -= slope[axis];
    }
}

/// The dot product of two plane vectors.
fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// `factor` times `v`.
fn scaled(factor: f64, v: [f64; 2]) -> [f64; 2] {
    [factor * v[0], factor * v[1]]
}

impl Differentiable<f64> for Geometry {
    fn dim(&self) -> usize {
        PARAMETERS
    }

    /// The energy at `x`, or NaN if the solve fails.
    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        self.evaluate(&self.positions_from(x))
            .map_or(f64::NAN, |(_, energy, _)| energy)
    }

    /// See the [module documentation](self) for the terms.
    fn gradient(&self, x: &[f64], gradient: &mut [f64], _scratch: &mut [f64]) -> f64 {
        let positions = self.positions_from(x);
        let Ok(mut solver) = Solver::new() else {
            return f64::NAN;
        };
        let mut response = Response::ZERO;
        let mut joints = [[0.0; 2]; NODES];

        let Ok(terms) = self.analyze(&mut solver, &positions, &mut response) else {
            return f64::NAN;
        };

        if self
            .joint_gradient(&mut solver, &response, &mut joints)
            .is_err()
        {
            return f64::NAN;
        }

        for (pair, joint) in gradient.chunks_exact_mut(2).zip(&joints[COLUMNS..]) {
            pair.copy_from_slice(joint);
        }

        terms.energy(&self.weights)
    }
}

impl Parameterized<f64> for Geometry {
    fn read_parameters(&self, out: &mut [f64]) {
        for (pair, position) in out.chunks_exact_mut(2).zip(&self.positions[COLUMNS..]) {
            pair.copy_from_slice(position);
        }
    }

    fn write_parameters(&mut self, x: &[f64]) {
        self.positions = self.positions_from(x);
    }
}

#[cfg(test)]
mod tests {
    use tempering_core::gradient::check;

    use super::*;
    use crate::catalog::Section;

    /// Checks the analytic gradient of `design` against central differences.
    fn check_gradient(design: Design) -> check::Discrepancy<f64> {
        let geometry = Geometry::new(design, Weights::default());
        let mut x = [0.0; PARAMETERS];
        let mut workspace = [0.0; 2 * PARAMETERS];
        geometry.read_parameters(&mut x);

        // Joints off the grid, so the check does not sit on a symmetric point.
        for (index, entry) in x.iter_mut().enumerate() {
            *entry += 0.01 * f64::from(u8::try_from(index % 7).unwrap()) - 0.03;
        }

        check::gradient(&geometry, &x, 1.0e-5, &mut workspace).unwrap()
    }

    /// The gradient of mass and compliance matches finite differences.
    #[test]
    fn gradient_matches_differences() {
        let discrepancy = check_gradient(Design::ground_structure());

        assert!(discrepancy.is_within(1.0e-5), "{discrepancy:?}");
    }

    /// The adjoint gradient of the stress penalty matches finite differences on a design
    /// of the lightest profile, where many members are overstressed.
    #[test]
    fn stress_gradient_matches_differences() {
        let light = Design::uniform(Section::from_code(1).unwrap());
        let (terms, ..) = Geometry::new(light, Weights::default())
            .evaluate(&light.positions())
            .unwrap();

        assert!(terms.overstress > 0.1, "{terms:?}");

        let discrepancy = check_gradient(light);

        assert!(discrepancy.is_within(1.0e-5), "{discrepancy:?}");
    }

    /// The stress gradient also matches on a light design with absent members: their
    /// residual stiffness is part of `K`, so the adjoint term `-lambda^T dK u` runs over them
    /// although the penalty itself has no term for them.
    #[test]
    fn stress_gradient_matches_differences_with_absent_members() {
        let mut design = Design::uniform(Section::from_code(1).unwrap());

        for member in (0..crate::layout::MEMBERS).step_by(5) {
            design = design.with_section(member, Section::ABSENT);
        }

        let (terms, ..) = Geometry::new(design, Weights::default())
            .evaluate(&design.positions())
            .unwrap();

        assert!(terms.overstress > 0.1, "{terms:?}");

        let discrepancy = check_gradient(design);

        assert!(discrepancy.is_within(1.0e-5), "{discrepancy:?}");
    }

    /// The energy at the design's own positions is the energy the annealer sees, bit for
    /// bit.
    #[test]
    fn energy_at_the_design_matches_the_bridge() {
        let design = Design::ground_structure();
        let bridge = crate::Bridge::new(design, Weights::default()).unwrap();
        let (terms, energy, _) = Geometry::new(design, Weights::default())
            .evaluate(&design.positions())
            .unwrap();

        assert_eq!(terms, *bridge.terms());
        assert_eq!(energy, tempering::TransactionalProblem::energy(&bridge));
    }

    /// Joints with members get the annealer's boxes; joints without stay where they are.
    #[test]
    fn bounds_are_the_joint_boxes() {
        let [lower, upper] = joint_boxes(&Design::ground_structure());

        assert_eq!([lower[0], lower[1]], [-0.75, 1.25]);
        assert_eq!([upper[0], upper[1]], [0.75, 2.75]);
        assert_eq!(upper[PARAMETERS - 2], 12.75);

        let [lower, upper] = joint_boxes(&Design::uniform(Section::ABSENT));

        assert_eq!(lower, upper);
    }
}
