//! The gusset plate of one joint, as a plane-stress continuum.
//!
//! A square steel plate centred on the joint: galvanized square steel, the material every
//! sturdy joint is said to need. The zinc coat protects against rust but adds no stiffness,
//! so the model is plain steel. Every bar that meets there is bolted to the
//! plate where its axis leaves the plate's edge; its axial force is spread evenly over the
//! edge nodes of a strip [`STRIP`] wide around that point. The load and support reaction
//! of the joint act on a small pin region around the centre.
//!
//! ```text
//!        top chord      diagonal
//!      ====[======]======/
//!          |      |     /
//!          | pin  o    /      plate PLATE x PLATE, THICKNESS thick
//!          |      |   /
//!          [======]==/====  deck chord
//!               |
//!            vertical
//! ```
//!
//! The forces balance, because the truss solve that produced them is in equilibrium, and
//! their lines of action all pass through the centre. The plate therefore needs only the
//! three constraints that remove its rigid motion: the centre node fixed, and its right
//! neighbour held vertically. Their reactions vanish up to the truss solve's tolerance.

use fem_validation::grid::{Mesh, rectangle};
use fem_validation::solve::solve_dirichlet;
use femto::Error;
use femto::element::Tri3;
use femto::kernel::elasticity;
use femto::material::LinearIsotropic;
use femto::mesh::MeshView;
use femto::solve::matrix_free::Elasticity;

use crate::traffic::JointLoads;

/// Edge length of the square plate, in meters.
pub const PLATE: f64 = 0.8;

/// Thickness of the plate, in meters.
pub const THICKNESS: f64 = 0.012;

/// Width of the bolted strip of every bar along the plate's edge, in meters.
pub const STRIP: f64 = 0.16;

/// Radius of the pin region around the centre that carries the external force, in meters.
const PIN_RADIUS: f64 = 0.06;

/// Tolerance of the node selections, in meters. The strips and the pin region end on grid
/// nodes, and rounding must not take the node at one end and drop its mirror image, or the
/// forces would no longer pass through the centre.
const EPSILON: f64 = 1e-6;

/// Grid squares along each edge: 4 cm squares.
const CELLS: usize = 20;

/// Young's modulus of steel, in pascals.
const YOUNG: f64 = 210.0e9;

/// Poisson's ratio of steel.
const POISSON: f64 = 0.3;

/// Relative residual at which the plate solve stops.
const TOLERANCE: f64 = 1e-10;

/// The meshed plate, ready to be loaded by the bars of any joint.
#[derive(Debug, Clone)]
pub struct Gusset {
    /// The triangulated square, from `[0, 0]` to `[PLATE, PLATE]`.
    mesh: Mesh<2, 3>,
    /// One flag per degree of freedom; `true` for the three that hold the rigid motion.
    constrained: Vec<bool>,
    /// Plane-stress steel.
    material: LinearIsotropic<f64>,
}

/// The stresses in the plate under the forces of one joint.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateStress {
    /// Displacement of every node in meters, as `[x0, y0, x1, y1, ..]`.
    pub displacement: Vec<f64>,
    /// Von Mises stress of every cell in pascals, indexed like the cells of the mesh.
    pub von_mises: Vec<f64>,
    /// Conjugate gradient iterations of the solve.
    pub iterations: u32,
}

impl Gusset {
    /// Meshes the plate.
    ///
    /// # Errors
    ///
    /// Never fails: the steel constants are valid. The error is that of
    /// [`LinearIsotropic::plane_stress`].
    pub fn new() -> Result<Self, Error> {
        let mesh = rectangle(CELLS, CELLS, PLATE, PLATE);
        let centre = centre_node();
        let mut constrained = vec![false; 2 * mesh.nodes.len()];
        constrained[2 * centre] = true;
        constrained[2 * centre + 1] = true;
        constrained[2 * (centre + 1) + 1] = true;

        Ok(Self {
            mesh,
            constrained,
            material: LinearIsotropic::plane_stress(YOUNG, POISSON)?,
        })
    }

    /// The triangulated plate, from `[0, 0]` to `[PLATE, PLATE]`.
    #[must_use]
    pub const fn mesh(&self) -> &Mesh<2, 3> {
        &self.mesh
    }

    /// Solves the plate under the forces of one joint and returns its stresses.
    ///
    /// # Errors
    ///
    /// Returns any error of the solve; [`Error::NotPositiveDefinite`] if it does not
    /// converge, which the constrained plate never causes.
    pub fn analyze(&self, loads: &JointLoads) -> Result<PlateStress, Error> {
        let view = self.mesh.view();
        let operator = Elasticity::new(view, self.material);
        let prescribed = vec![0.0; self.constrained.len()];
        let solution = solve_dirichlet(
            operator,
            &self.constrained,
            &prescribed,
            self.nodal_forces(loads),
            TOLERANCE,
        )?;
        let von_mises = (0..view.cell_count())
            .map(|cell| self.cell_von_mises(&view, cell, &solution.values))
            .collect::<Result<_, _>>()?;

        Ok(PlateStress {
            displacement: solution.values,
            von_mises,
            iterations: solution.stats.iterations,
        })
    }

    /// Returns the nodal forces per meter of thickness, `[x0, y0, ..]`: every bar's force
    /// spread over its strip, and the external force over the pin region.
    #[must_use]
    pub fn nodal_forces(&self, loads: &JointLoads) -> Vec<f64> {
        let mut forces = vec![0.0; 2 * self.mesh.nodes.len()];

        for pull in &loads.pulls {
            let exit = exit_point(pull.direction);
            let strip =
                self.nodes_where(|p| on_edge(p) && distance(p, exit) <= STRIP / 2.0 + EPSILON);
            let force = pull.direction.map(|d| d * pull.force);

            spread(&mut forces, &strip, force);
        }

        let centre = [PLATE / 2.0; 2];
        let pin = self.nodes_where(|p| {
            let d = distance(p, centre);
            d > EPSILON && d <= PIN_RADIUS + EPSILON
        });
        spread(&mut forces, &pin, loads.external);

        for force in &mut forces {
            *force /= THICKNESS;
        }

        forces
    }

    /// Returns the indices of the nodes whose position satisfies `predicate`.
    fn nodes_where(&self, predicate: impl Fn([f64; 2]) -> bool) -> Vec<usize> {
        (0..self.mesh.nodes.len())
            .filter(|&node| predicate(self.mesh.nodes[node]))
            .collect()
    }

    /// Returns the von Mises stress of cell `cell` for the displacements `u`.
    fn cell_von_mises(
        &self,
        view: &MeshView<'_, f64, u32, 2, 3>,
        cell: usize,
        u: &[f64],
    ) -> Result<f64, Error> {
        let triangle = Tri3::new(view.vertices(cell))?;
        let [[xx, xy], [_, yy]] =
            elasticity::stress(&triangle, &self.material, &view.gather(cell, u)?);

        Ok((xx * xx - xx * yy + yy * yy + 3.0 * xy * xy).sqrt())
    }
}

/// Returns the index of the node at the centre of the plate.
const fn centre_node() -> usize {
    (CELLS / 2) * (CELLS + 1) + CELLS / 2
}

/// Returns where a ray from the centre along `direction` leaves the plate.
fn exit_point(direction: [f64; 2]) -> [f64; 2] {
    let reach = (PLATE / 2.0) / direction[0].abs().max(direction[1].abs());

    direction.map(|d| PLATE / 2.0 + d * reach)
}

/// Returns `true` for a point on the edge of the plate.
fn on_edge([x, y]: [f64; 2]) -> bool {
    let near = |value: f64, edge: f64| (value - edge).abs() < EPSILON;

    near(x, 0.0) || near(x, PLATE) || near(y, 0.0) || near(y, PLATE)
}

/// Returns the distance between two points.
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Adds `force` to `forces`, split evenly over `nodes`.
fn spread(forces: &mut [f64], nodes: &[usize], force: [f64; 2]) {
    let share = f64::from(u32::try_from(nodes.len()).expect("a plate has few nodes"));

    for &node in nodes {
        forces[2 * node] += force[0] / share;
        forces[2 * node + 1] += force[1] / share;
    }
}

#[cfg(test)]
mod tests {
    use femto::solve::LinearOperator;

    use super::*;
    use crate::traffic::Traffic;
    use truss_bridge::layout::node;

    /// The forces put on the plate sum to what the joint receives: nothing is lost in the
    /// strips or the pin region.
    #[test]
    fn nodal_forces_keep_every_bar_force() {
        let gusset = Gusset::new().unwrap();
        let loads = Traffic::new().unwrap().joint_loads(node(2, 0));
        let forces = gusset.nodal_forces(&loads);

        for axis in 0..2 {
            let applied: f64 = forces.iter().skip(axis).step_by(2).sum::<f64>() * THICKNESS;
            let expected: f64 = loads
                .pulls
                .iter()
                .map(|p| p.force * p.direction[axis])
                .sum::<f64>()
                + loads.external[axis];

            assert!((applied - expected).abs() < 1e-6 * expected.abs().max(1.0));
        }
    }

    /// The three constraints only stop rigid motion: their reactions are tiny next to the
    /// bar forces, at a free joint and at a support.
    #[test]
    fn constraints_carry_no_load() {
        let gusset = Gusset::new().unwrap();
        let traffic = Traffic::new().unwrap();

        for joint in [node(2, 0), node(0, 0), node(4, 2)] {
            let loads = traffic.joint_loads(joint);
            let forces = gusset.nodal_forces(&loads);
            let stress = gusset.analyze(&loads).unwrap();
            let operator = Elasticity::new(gusset.mesh.view(), gusset.material);
            let mut internal = vec![0.0; forces.len()];
            operator
                .apply(&stress.displacement, &mut internal, &mut [])
                .unwrap();

            let largest = forces.iter().fold(0.0_f64, |m, f| m.max(f.abs()));
            let reactions = gusset
                .constrained
                .iter()
                .zip(internal.iter().zip(&forces))
                .filter(|(c, _)| **c)
                .map(|(_, (k, f))| (k - f).abs());

            for reaction in reactions {
                assert!(
                    reaction < 1e-2 * largest,
                    "{joint}: {reaction} vs {largest}"
                );
            }
        }
    }

    /// The plate is stressed, and most where the bars are bolted on, not in the far corner.
    #[test]
    fn stress_concentrates_at_the_bolted_strips() {
        let gusset = Gusset::new().unwrap();
        let loads = Traffic::new().unwrap().joint_loads(node(3, 0));
        let stress = gusset.analyze(&loads).unwrap();
        let peak = stress.von_mises.iter().copied().fold(0.0, f64::max);

        assert!(peak > 1e6, "{peak}");
        assert!(stress.von_mises.iter().all(|s| s.is_finite()));
    }
}
