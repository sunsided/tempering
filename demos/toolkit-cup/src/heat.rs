//! Transient heat conduction in the cup, one backward Euler step at a time.
//!
//! The semi-discrete heat equation is `C dT/dt + K T = 0`: `C` the lumped heat capacity of
//! every node, `K` the conductivity operator, and no source, since the outside is
//! insulated. A backward Euler step of length `dt` solves
//!
//! ```text
//! (C / dt + K) T_new = C / dt T_old
//! ```
//!
//! with Jacobi-preconditioned conjugate gradients, warm-started from `T_old`. The step is
//! unconditionally stable, so `dt` is chosen for the picture, not for stability. `K` maps
//! the constant field to zero, which makes `sum(C T)`, the stored heat, an invariant of
//! every step up to the solver tolerance.
//!
//! Materials per meter of depth: a porcelain cup and water. Real liquid also moves, and
//! that convection carries heat far faster than conduction alone; the liquid gets an
//! effective conductivity of ten times water's to stand in for it.

use femto::Error;
use femto::kernel::integrated::{diffusion, mass};
use femto::mesh::MeshView;
use femto::solve::preconditioner::Jacobi;
use femto::solve::{ConjugateGradient, Criteria, Diagonal, LinearOperator, Workspace};
use tempering_core::StopReason;

use crate::geometry::{Cup, Region};

/// Thermal conductivity of porcelain, in W/(m K).
pub const WALL_CONDUCTIVITY: f64 = 1.5;

/// Volumetric heat capacity of porcelain (2300 kg/m^3 at 1000 J/(kg K)), in J/(m^3 K).
pub const WALL_CAPACITY: f64 = 2.3e6;

/// Effective conductivity of the liquid: ten times water's 0.6 W/(m K), for convection.
pub const LIQUID_CONDUCTIVITY: f64 = 6.0;

/// Volumetric heat capacity of water, in J/(m^3 K).
pub const LIQUID_CAPACITY: f64 = 4.18e6;

/// Temperature of the cup before the liquid is poured in, in degrees Celsius.
pub const COLD: f64 = 20.0;

/// Temperature of the freshly poured liquid, in degrees Celsius.
pub const HOT: f64 = 90.0;

/// Relative residual at which a step's solve stops.
const TOLERANCE: f64 = 1e-10;

/// Most conjugate gradient iterations a step may take.
const MAX_ITERATIONS: u32 = 2_000;

/// What one step cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepStats {
    /// Conjugate gradient iterations of the step's solve.
    pub iterations: u32,
}

/// The cup with its current temperatures.
#[derive(Debug)]
pub struct Simulation {
    /// The mesh and the region of every cell.
    cup: Cup,
    /// Conductivity of every cell in W/(m K), indexed like the cells.
    conductivity: Vec<f64>,
    /// Lumped heat capacity of every node, per meter of depth, in J/(m K).
    capacity: Vec<f64>,
    /// Temperature of every node in degrees Celsius.
    temperature: Vec<f64>,
    /// Simulated time since the liquid was poured, in seconds.
    time: f64,
    /// The solver, reused across steps.
    cg: ConjugateGradient<f64>,
    /// Room for the inverse diagonal of the Jacobi preconditioner.
    diagonal: Vec<f64>,
    /// Room for the solver's work vectors.
    buffer: Vec<f64>,
    /// Room for the right-hand side of a step.
    rhs: Vec<f64>,
}

impl Simulation {
    /// Creates the cup at [`COLD`] with the liquid at [`HOT`], at time zero.
    ///
    /// # Errors
    ///
    /// Returns the error of an element kernel, which the generated mesh never causes.
    pub fn new() -> Result<Self, Error> {
        let cup = Cup::new();
        let conductivity = cup.regions.iter().map(|&r| conductivity_of(r)).collect();
        let capacity = lumped_capacity(&cup)?;
        let temperature = initial_temperature(&cup);
        let nodes = cup.nodes.len();
        let criteria = Criteria::relative(TOLERANCE).with_max_iterations(MAX_ITERATIONS);

        Ok(Self {
            cup,
            conductivity,
            capacity,
            temperature,
            time: 0.0,
            cg: ConjugateGradient::new(criteria)?,
            diagonal: vec![0.0; nodes],
            buffer: vec![0.0; 5 * nodes],
            rhs: vec![0.0; nodes],
        })
    }

    /// Advances the temperatures by one backward Euler step of `dt` seconds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositiveDefinite`] if the solve stops without converging, which
    /// a positive `dt` never causes, and any error of the operator or the solver.
    pub fn step(&mut self, dt: f64) -> Result<StepStats, Error> {
        let operator = HeatOperator {
            mesh: self.cup.view()?,
            conductivity: &self.conductivity,
            capacity: &self.capacity,
            rate: dt.recip(),
        };

        for ((rhs, &c), &t) in self
            .rhs
            .iter_mut()
            .zip(&self.capacity)
            .zip(&self.temperature)
        {
            *rhs = c * t / dt;
        }

        let jacobi = Jacobi::new(&operator, &mut self.diagonal)?;
        let mut workspace = Workspace::for_solve(&mut self.buffer, &operator, &jacobi)?;
        self.cg.reset();

        let stop = self.cg.solve(
            &operator,
            &jacobi,
            &self.rhs,
            &mut self.temperature,
            &mut workspace,
        )?;

        if stop != StopReason::Converged {
            return Err(Error::NotPositiveDefinite);
        }

        self.time += dt;

        Ok(StepStats {
            iterations: self.cg.stats().iterations,
        })
    }

    /// The meshed cup.
    #[must_use]
    pub const fn cup(&self) -> &Cup {
        &self.cup
    }

    /// Temperature of every node in degrees Celsius, indexed like the nodes of
    /// [`cup`](Self::cup).
    #[must_use]
    pub fn temperatures(&self) -> &[f64] {
        &self.temperature
    }

    /// Simulated time since the liquid was poured, in seconds.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// The stored heat `sum(C T)` relative to 0 °C, per meter of depth, in J/m.
    #[must_use]
    pub fn heat(&self) -> f64 {
        self.capacity
            .iter()
            .zip(&self.temperature)
            .map(|(c, t)| c * t)
            .sum()
    }

    /// The temperature both regions approach: the capacity-weighted mean.
    #[must_use]
    pub fn equilibrium(&self) -> f64 {
        self.heat() / self.capacity.iter().sum::<f64>()
    }

    /// Capacity-weighted mean temperature of the nodes that touch `region`, in degrees
    /// Celsius. Nodes on the wall-liquid interface count for both regions.
    #[must_use]
    pub fn mean_of(&self, region: Region) -> f64 {
        let touches = nodes_of(&self.cup, region);
        let (heat, capacity) = touches
            .iter()
            .zip(self.capacity.iter().zip(&self.temperature))
            .filter(|(touch, _)| **touch)
            .fold((0.0, 0.0), |(h, c), (_, (&ci, &ti))| (h + ci * ti, c + ci));

        heat / capacity
    }
}

/// The operator `rate * C + K` of a backward Euler step, applied cell by cell.
///
/// It is [`femto::solve::matrix_free::Diffusion`] with a conductivity per cell instead of
/// one for the whole mesh, plus the lumped capacity on the diagonal.
struct HeatOperator<'a> {
    /// The mesh of the cup.
    mesh: MeshView<'a, f64, u32, 2, 3>,
    /// Conductivity of every cell.
    conductivity: &'a [f64],
    /// Lumped heat capacity of every node.
    capacity: &'a [f64],
    /// One over the time step, in 1/s.
    rate: f64,
}

impl LinearOperator<f64> for HeatOperator<'_> {
    fn dim(&self) -> usize {
        self.capacity.len()
    }

    fn apply(&self, x: &[f64], out: &mut [f64], _scratch: &mut [f64]) -> Result<(), Error> {
        for ((out, &c), &x) in out.iter_mut().zip(self.capacity).zip(x) {
            *out = self.rate * c * x;
        }

        let mut local = [0.0; 3];

        for (cell, &k) in self.conductivity.iter().enumerate() {
            let values = self.mesh.gather::<1>(cell, x)?.map(|[value]| value);
            diffusion::apply(&self.mesh.element(cell)?, k, &values, &mut local)?;
            self.mesh.scatter_add(cell, &local.map(|v| [v]), out)?;
        }

        Ok(())
    }
}

impl Diagonal<f64> for HeatOperator<'_> {
    fn diagonal(&self, out: &mut [f64]) -> Result<(), Error> {
        for (out, &c) in out.iter_mut().zip(self.capacity) {
            *out = self.rate * c;
        }

        let mut local = [0.0; 3];

        for (cell, &k) in self.conductivity.iter().enumerate() {
            diffusion::diagonal(&self.mesh.element(cell)?, k, &mut local)?;
            self.mesh.scatter_add(cell, &local.map(|v| [v]), out)?;
        }

        Ok(())
    }
}

/// Returns the conductivity of `region` in W/(m K).
const fn conductivity_of(region: Region) -> f64 {
    match region {
        Region::Wall => WALL_CONDUCTIVITY,
        Region::Liquid => LIQUID_CONDUCTIVITY,
    }
}

/// Returns the volumetric heat capacity of `region` in J/(m^3 K).
const fn capacity_of(region: Region) -> f64 {
    match region {
        Region::Wall => WALL_CAPACITY,
        Region::Liquid => LIQUID_CAPACITY,
    }
}

/// Returns the row-sum lumped heat capacity of every node of `cup`.
fn lumped_capacity(cup: &Cup) -> Result<Vec<f64>, Error> {
    let mesh = cup.view()?;
    let mut capacity = vec![0.0; cup.nodes.len()];
    let mut local = [0.0; 3];

    for (cell, &region) in cup.regions.iter().enumerate() {
        mass::lumped(&mesh.element(cell)?, capacity_of(region), &mut local)?;
        mesh.scatter_add(cell, &local.map(|v| [v]), &mut capacity)?;
    }

    Ok(capacity)
}

/// Returns [`HOT`] for nodes inside the liquid and [`COLD`] for nodes of the cup, the
/// interface included: the liquid has just been poured into the cold cup.
fn initial_temperature(cup: &Cup) -> Vec<f64> {
    nodes_of(cup, Region::Wall)
        .into_iter()
        .map(|in_wall| if in_wall { COLD } else { HOT })
        .collect()
}

/// Returns, for every node of `cup`, whether a cell of `region` uses it.
fn nodes_of(cup: &Cup, region: Region) -> Vec<bool> {
    let mut touches = vec![false; cup.nodes.len()];

    for (cell, _) in cup
        .cells
        .iter()
        .zip(&cup.regions)
        .filter(|(_, r)| **r == region)
    {
        for &node in cell {
            touches[node as usize] = true;
        }
    }

    touches
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stored heat is the same after many steps, up to the solver tolerance.
    #[test]
    fn steps_conserve_the_stored_heat() {
        let mut simulation = Simulation::new().unwrap();
        let before = simulation.heat();

        for _ in 0..50 {
            simulation.step(2.0).unwrap();
        }

        assert!((simulation.heat() - before).abs() < 1e-8 * before.abs());
    }

    /// Temperatures never leave the initial range: with lumped capacity on a mesh without
    /// obtuse triangles, backward Euler keeps the discrete maximum principle.
    #[test]
    fn temperatures_stay_between_cold_and_hot() {
        let mut simulation = Simulation::new().unwrap();

        for _ in 0..50 {
            simulation.step(2.0).unwrap();

            for &t in simulation.temperatures() {
                assert!((COLD - 1e-6..=HOT + 1e-6).contains(&t), "{t}");
            }
        }
    }

    /// The cup warms, the liquid cools, and both approach the capacity-weighted mean.
    #[test]
    fn cup_and_liquid_meet_at_the_equilibrium() {
        let mut simulation = Simulation::new().unwrap();
        let equilibrium = simulation.equilibrium();
        let (cup_before, liquid_before) = (
            simulation.mean_of(Region::Wall),
            simulation.mean_of(Region::Liquid),
        );

        for _ in 0..400 {
            simulation.step(30.0).unwrap();
        }

        let cup = simulation.mean_of(Region::Wall);
        let liquid = simulation.mean_of(Region::Liquid);

        assert!(cup > cup_before && liquid < liquid_before);
        assert!(
            (cup - equilibrium).abs() < 0.1,
            "cup {cup}, equilibrium {equilibrium}"
        );
        assert!((liquid - equilibrium).abs() < 0.1, "liquid {liquid}");
    }
}
