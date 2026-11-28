//! The truss under a vehicle crossing the deck.
//!
//! The truss is the [`truss_bridge`] ground structure reduced to a Pratt truss: deck, middle
//! and top chords, every vertical, and in every panel the diagonal that falls toward
//! mid-span. Every cell of the grid stays triangulated, so the truss is rigid. The loads are
//! the deck loads of [`LOADS`] plus [`VEHICLE_LOAD`], shared between the two deck joints on
//! either side of the vehicle in proportion to its distance from them.

use truss_bridge::analysis::{Response, Solver};
use truss_bridge::catalog::Section;
use truss_bridge::design::grid_position;
use truss_bridge::layout::{COLUMNS, DOFS, LOADS, MEMBER_NODES, SPACING, SUPPORTED, node};
use truss_bridge::view::{self, Member};
use truss_bridge::{Design, Error};

/// Weight of the vehicle crossing the deck, in newtons.
pub const VEHICLE_LOAD: f64 = 200_000.0;

/// Code of the profile every bar is made of: `St 20`, a steel bar of 20 cm^2.
const STEEL_20: u8 = 5;

/// The bridge with the vehicle at one position and the response to it.
#[derive(Debug)]
pub struct Traffic {
    /// The Pratt truss.
    design: Design,
    /// The stiffness solve, holding the bars of the design.
    solver: Solver,
    /// Displacements and bar stresses under the current loads.
    response: Response,
    /// The current load vector in newtons, deck loads plus vehicle.
    load: [f64; DOFS],
    /// Position of the vehicle along the deck, in meters from the left support.
    vehicle: f64,
}

impl Traffic {
    /// Builds the bridge with the vehicle at mid-span and solves it.
    ///
    /// # Errors
    ///
    /// Returns any error of the truss solve, which the rigid Pratt truss never causes.
    pub fn new() -> Result<Self, Error> {
        let design = pratt();
        let mut solver = Solver::new()?;
        let mut response = Response::ZERO;
        solver.solve(&design, &mut response)?;

        let mut traffic = Self {
            design,
            solver,
            response,
            load: LOADS,
            vehicle: 0.0,
        };
        traffic.place_vehicle(span() / 2.0)?;

        Ok(traffic)
    }

    /// Moves the vehicle to `position` meters from the left support, clamped to the deck,
    /// and solves the truss for the new loads.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotConverged`] if the solve hits its iteration limit, and
    /// [`Error::Fem`] for anything the solver reports.
    pub fn place_vehicle(&mut self, position: f64) -> Result<(), Error> {
        self.vehicle = position.clamp(0.0, span());
        self.load = loads_with_vehicle(self.vehicle);

        let cost = self
            .solver
            .solve_load(&self.load, &mut self.response.displacement)?;
        self.response.iterations = cost.iterations;
        self.response.applications = cost.applications;
        self.recover_stresses();
        self.response.compliance = dot(&self.load, &self.response.displacement);

        Ok(())
    }

    /// The present bars with their positions and stresses, ready to draw.
    pub fn members(&self) -> impl Iterator<Item = Member> + '_ {
        view::members(&self.design, &self.response)
    }

    /// Displacements and bar stresses under the current loads.
    #[must_use]
    pub const fn response(&self) -> &Response {
        &self.response
    }

    /// Position of the vehicle along the deck, in meters from the left support.
    #[must_use]
    pub const fn vehicle(&self) -> f64 {
        self.vehicle
    }

    /// The forces that meet at joint `joint`: one pull per present bar, and the external
    /// load plus support reaction.
    ///
    /// The bars pull on the joint along their axis, away from it in tension. The external
    /// force is the load on the joint plus, at a support, the reaction that balances it.
    ///
    /// # Panics
    ///
    /// Panics if `joint` is not a joint of the layout.
    #[must_use]
    pub fn joint_loads(&self, joint: usize) -> JointLoads {
        let positions = self.design.positions();
        let pulls: Vec<Pull> = self
            .members()
            .filter(|member| member.ends.contains(&joint))
            .map(|member| {
                let other = if member.ends[0] == joint {
                    member.ends[1]
                } else {
                    member.ends[0]
                };
                let [dx, dy] = [
                    positions[other][0] - positions[joint][0],
                    positions[other][1] - positions[joint][1],
                ];
                let length = dx.hypot(dy);

                Pull {
                    direction: [dx / length, dy / length],
                    force: member.stress * member.profile.area,
                }
            })
            .collect();

        let mut external = [self.load[2 * joint], self.load[2 * joint + 1]];

        for axis in 0..2 {
            if SUPPORTED[2 * joint + axis] {
                let pulled: f64 = pulls.iter().map(|p| p.force * p.direction[axis]).sum();
                external[axis] = -pulled;
            }
        }

        JointLoads { pulls, external }
    }

    /// Recomputes the axial stress of every present bar from the displacements.
    fn recover_stresses(&mut self) {
        let bars = self.solver.bars();

        for (member, stress) in self.response.stress.iter_mut().enumerate() {
            *stress = self
                .design
                .section(member)
                .profile()
                .map_or(0.0, |profile| {
                    profile.youngs_modulus * bars[member].strain(&self.response.displacement)
                });
        }
    }
}

/// The forces of the bars meeting at one joint, and what else acts on it.
#[derive(Debug, Clone, PartialEq)]
pub struct JointLoads {
    /// One entry per present bar at the joint.
    pub pulls: Vec<Pull>,
    /// Load plus support reaction at the joint, in newtons, `[x, y]`.
    pub external: [f64; 2],
}

/// The axial force of one bar acting on a joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pull {
    /// Unit vector from the joint along the bar.
    pub direction: [f64; 2],
    /// Axial force in newtons, positive in tension: the bar pulls the joint along
    /// [`direction`](Self::direction).
    pub force: f64,
}

/// Returns the length of the deck between the supports, in meters.
#[must_use]
pub fn span() -> f64 {
    deck_x(COLUMNS - 1)
}

/// Returns the position along the deck of the joint in column `column`, in meters.
fn deck_x(column: usize) -> f64 {
    grid_position(node(column, 0))[0]
}

/// Returns the Pratt truss: every chord and vertical, and per panel the diagonal falling
/// toward mid-span, all in `St 20`.
fn pratt() -> Design {
    let steel = Section::from_code(STEEL_20).expect("St 20 is in the catalog");
    let mut design = Design::uniform(Section::ABSENT);

    for (member, &[a, b]) in MEMBER_NODES.iter().enumerate() {
        if is_pratt_member(a, b) {
            design = design.with_section(member, steel);
        }
    }

    design
}

/// Returns `true` for the members of the Pratt truss between joints `a` and `b`, `a < b`.
fn is_pratt_member(a: usize, b: usize) -> bool {
    let diagonal = a % COLUMNS != b % COLUMNS && a / COLUMNS != b / COLUMNS;

    if !diagonal {
        return true;
    }

    // Diagonals join column c to c + 1 between rows r and r + 1. In the left half the one
    // from (c, r + 1) down to (c + 1, r) falls toward mid-span; in the right half its mirror.
    let column = (a % COLUMNS).min(b % COLUMNS);
    let row = a / COLUMNS;
    let falling = [a, b] == sorted(node(column, row + 1), node(column + 1, row));
    let left_half = 2 * column + 1 < COLUMNS;

    falling == left_half
}

/// Returns the two joints in ascending order.
const fn sorted(a: usize, b: usize) -> [usize; 2] {
    if a < b { [a, b] } else { [b, a] }
}

/// Returns the deck loads plus the vehicle at `position`, shared between the deck joints on
/// either side.
fn loads_with_vehicle(position: f64) -> [f64; DOFS] {
    let mut load = LOADS;
    let left = (0..COLUMNS - 1)
        .rev()
        .find(|&column| deck_x(column) <= position)
        .unwrap_or(0);
    let share = (position - deck_x(left)) / SPACING;

    load[2 * node(left, 0) + 1] -= VEHICLE_LOAD * (1.0 - share);
    load[2 * node(left + 1, 0) + 1] -= VEHICLE_LOAD * share;

    load
}

/// Returns the dot product of two vectors of equal length.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use truss_bridge::layout::{MEMBERS, ROWS};

    use super::*;

    /// The Pratt truss has chords, verticals and one diagonal per panel and level.
    #[test]
    fn pratt_has_one_diagonal_per_panel() {
        let design = pratt();
        let present = (0..MEMBERS)
            .filter(|&m| design.section(m).is_present())
            .count();
        let chords = ROWS * (COLUMNS - 1);
        let verticals = (ROWS - 1) * COLUMNS;
        let diagonals = (ROWS - 1) * (COLUMNS - 1);

        assert_eq!(present, chords + verticals + diagonals);
    }

    /// The vehicle's weight is fully on the deck wherever it stands.
    #[test]
    fn vehicle_load_is_shared_without_loss() {
        let deck: f64 = LOADS.iter().sum();

        for step in 0..=24 {
            let position = span() * f64::from(step) / 24.0;
            let total: f64 = loads_with_vehicle(position).iter().sum();

            assert!((total - deck + VEHICLE_LOAD).abs() < 1e-6, "{position}");
        }
    }

    /// The solve converges for every vehicle position, and the deflection stays small.
    #[test]
    fn solves_for_every_position() {
        let mut traffic = Traffic::new().unwrap();

        for step in 0..=24 {
            traffic
                .place_vehicle(span() * f64::from(step) / 24.0)
                .unwrap();

            assert!(traffic.response().peak_displacement() < 0.05);
        }
    }

    /// With the vehicle at mid-span the deck chord is pulled and the top chord pushed.
    #[test]
    fn chords_carry_bending_as_tension_and_compression() {
        let traffic = Traffic::new().unwrap();
        let chord = |row: usize| {
            traffic
                .members()
                .find(|m| m.ends == [node(3, row), node(4, row)])
                .unwrap()
                .stress
        };

        assert!(chord(0) > 0.0);
        assert!(chord(ROWS - 1) < 0.0);
    }

    /// The bar forces at a free joint balance its load; at a support the reaction does.
    #[test]
    fn joint_forces_balance() {
        let traffic = Traffic::new().unwrap();

        for joint in [node(0, 0), node(2, 0), node(3, 1), node(5, 2)] {
            let loads = traffic.joint_loads(joint);
            let largest = loads
                .pulls
                .iter()
                .map(|p| p.force.abs())
                .fold(1.0, f64::max);

            for axis in 0..2 {
                let sum: f64 = loads
                    .pulls
                    .iter()
                    .map(|p| p.force * p.direction[axis])
                    .sum();

                assert!(
                    (sum + loads.external[axis]).abs() < 1e-3 * largest,
                    "{joint}"
                );
            }
        }
    }
}
