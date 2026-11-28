//! The cantilever's unit responses, and the displacement for any load and modulus.
//!
//! The beam is [`Beam::SLENDER`], clamped at `x = 0`. Two downward loads act on it: a shear
//! `P` spread over the end face, and a point load `Q` on the top surface at mid-span. Two
//! sensors read the downward deflection `w = [w_mid, w_tip]` at mid-height, at mid-span and
//! at the tip. In linear elasticity
//!
//! ```text
//! w(E, P, Q) = (1 / E) · (P · g_end + Q · g_mid)
//! ```
//!
//! where `g_end` and `g_mid` are the deflections under a unit load of each kind at unit
//! modulus. Two femto solves give both, and every other case follows exactly.

use fem_validation::cantilever::Beam;
use fem_validation::grid::{Mesh, rectangle, right_edges};
use fem_validation::patch::traction_load;
use fem_validation::solve::solve_dirichlet;
use femto_core::Error;
use femto_core::material::LinearIsotropic;
use femto_solve::matrix_free::Elasticity;

/// Grid squares through the height. Even, so a node sits at mid-height.
const CELLS_HIGH: usize = 4;

/// Grid squares along the beam: square cells on the 8 by 1 beam.
const CELLS_LONG: usize = 32;

/// Relative residual at which the solves stop.
const TOLERANCE: f64 = 1e-12;

/// One load case: the modulus and the two loads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    /// Young's modulus.
    pub modulus: f64,
    /// Total downward shear force on the end face.
    pub end: f64,
    /// Downward point force on the top surface at mid-span.
    pub mid: f64,
}

/// The discretized beam and its unit responses at the two sensors.
#[derive(Debug, Clone)]
pub struct Cantilever {
    /// Poisson's ratio and geometry.
    beam: Beam,
    /// The mesh.
    mesh: Mesh<2, 3>,
    /// The end-face edges the shear acts on.
    end_face: Vec<[u32; 2]>,
    /// The vertical degree of freedom of the top node at mid-span, where `Q` acts.
    load_dof: usize,
    /// The vertical degrees of freedom of the two sensors, `[mid-span, tip]`.
    sensor_dofs: [usize; 2],
    /// Deflections `[w_mid, w_tip]` under a unit end shear at unit modulus.
    pub unit_end: [f64; 2],
    /// Deflections `[w_mid, w_tip]` under a unit mid-span load at unit modulus.
    pub unit_mid: [f64; 2],
}

impl Cantilever {
    /// Discretizes the beam and computes the two unit responses.
    ///
    /// # Errors
    ///
    /// Returns any error of the two solves.
    pub fn new() -> Result<Self, Error> {
        let beam = Beam::SLENDER;
        let mesh = rectangle(CELLS_LONG, CELLS_HIGH, beam.length, beam.height);
        let middle_row = CELLS_HIGH / 2 * (CELLS_LONG + 1);
        let top_row = CELLS_HIGH * (CELLS_LONG + 1);
        let vertical = |node: usize| node * 2 + 1;
        let mut cantilever = Self {
            beam,
            mesh,
            end_face: right_edges(CELLS_LONG, CELLS_HIGH),
            load_dof: vertical(top_row + CELLS_LONG / 2),
            sensor_dofs: [
                vertical(middle_row + CELLS_LONG / 2),
                vertical(middle_row + CELLS_LONG),
            ],
            unit_end: [0.0; 2],
            unit_mid: [0.0; 2],
        };

        cantilever.unit_end = cantilever.solve(&Case {
            modulus: 1.0,
            end: 1.0,
            mid: 0.0,
        })?;
        cantilever.unit_mid = cantilever.solve(&Case {
            modulus: 1.0,
            end: 0.0,
            mid: 1.0,
        })?;

        Ok(cantilever)
    }

    /// Returns the deflections of `case` by superposing the unit responses.
    #[must_use]
    pub fn superpose(&self, case: &Case) -> [f64; 2] {
        let compliance = 1.0 / case.modulus;

        [0, 1].map(|sensor| {
            compliance * (case.end * self.unit_end[sensor] + case.mid * self.unit_mid[sensor])
        })
    }

    /// Returns the deflections `[w_mid, w_tip]` of `case` from a full femto solve.
    ///
    /// # Errors
    ///
    /// Returns an error for a modulus that is not positive and finite, and any error of the
    /// solve.
    pub fn solve(&self, case: &Case) -> Result<[f64; 2], Error> {
        let material = LinearIsotropic::plane_stress(case.modulus, self.beam.poisson)?;
        let traction = [0.0, -case.end / self.beam.height];
        let mut load = traction_load(&self.mesh, &self.end_face, traction)?;
        load[self.load_dof] -= case.mid;
        let clamped: Vec<bool> = self
            .mesh
            .nodes
            .iter()
            .flat_map(|[x, _]| [x.abs() < 1e-12; 2])
            .collect();
        let prescribed = vec![0.0; clamped.len()];
        let operator = Elasticity::new(self.mesh.view(), material);
        let solution = solve_dirichlet(operator, &clamped, &prescribed, load, TOLERANCE)?;

        Ok(self.sensor_dofs.map(|dof| -solution.values[dof]))
    }
}
