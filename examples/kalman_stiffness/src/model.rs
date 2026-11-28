//! The structure whose stiffness is estimated: a cantilever made of two regions.
//!
//! The beam of [`fem_validation::cantilever`] is split at mid-span. The root half and the
//! tip half have their own Young's modulus, and both are unknown to the estimator. Two
//! sensors read the downward deflection at mid-span and at the tip, under the end load.
//!
//! ```text
//!  clamped |====== root, E_root ======|====== tip, E_tip ======|  | P
//!          |                          ^ mid-span sensor        ^ tip sensor
//! ```
//!
//! One evaluation is one Jacobi-preconditioned conjugate gradient solve of the
//! two-dimensional plane-stress problem. The response is linear in the load but not in the
//! moduli, which is why the filter needs a solve per sigma point.

use core::cell::RefCell;

use fem_validation::cantilever::Beam;
use fem_validation::grid::{Mesh, rectangle, right_edges};
use fem_validation::patch::traction_load;
use fem_validation::solve::solve_dirichlet;
use femto_core::Error;
use femto_core::material::LinearIsotropic;
use femto_core::mesh::MeshView;
use femto_solve::matrix_free::Elasticity;
use femto_solve::{Diagonal, LinearOperator};

/// Grid squares through the height of the beam. Even, so a node sits at mid-height.
const CELLS_HIGH: usize = 2;

/// Grid squares along the beam: square cells on the 8 by 1 beam.
const CELLS_LONG: usize = 16;

/// Relative residual at which the solves stop.
const TOLERANCE: f64 = 1e-12;

/// The two-region cantilever, discretized once and solved for any pair of moduli.
#[derive(Debug, Clone)]
pub struct Cantilever {
    /// The beam geometry, Poisson's ratio and end load.
    beam: Beam,
    /// The mesh of the whole beam.
    mesh: Mesh<2, 3>,
    /// The cells of the root half, `x` below mid-span.
    root_cells: Vec<[u32; 3]>,
    /// The cells of the tip half.
    tip_cells: Vec<[u32; 3]>,
    /// One flag per degree of freedom; `true` at the clamped end.
    clamped: Vec<bool>,
    /// The load vector of the end shear.
    load: Vec<f64>,
    /// Degree of freedom of the downward deflection at mid-span, mid-height.
    mid_dof: usize,
    /// Degree of freedom of the downward deflection at the tip, mid-height.
    tip_dof: usize,
}

impl Cantilever {
    /// Discretizes the slender beam of [`Beam::SLENDER`].
    ///
    /// # Errors
    ///
    /// Returns an error of the load integration, which the generated mesh never causes.
    pub fn new() -> Result<Self, Error> {
        let beam = Beam::SLENDER;
        let mesh = rectangle(CELLS_LONG, CELLS_HIGH, beam.length, beam.height);
        let (root_cells, tip_cells) = split_at_mid_span(&mesh, beam.length / 2.0);
        let clamped = mesh
            .nodes
            .iter()
            .flat_map(|[x, _]| [x.abs() < 1e-12; 2])
            .collect();
        let traction = [0.0, -beam.load / beam.height];
        let load = traction_load(&mesh, &right_edges(CELLS_LONG, CELLS_HIGH), traction)?;
        let row = CELLS_HIGH / 2 * (CELLS_LONG + 1);

        Ok(Self {
            beam,
            mesh,
            root_cells,
            tip_cells,
            clamped,
            load,
            mid_dof: (row + CELLS_LONG / 2) * 2 + 1,
            tip_dof: (row + CELLS_LONG) * 2 + 1,
        })
    }

    /// Returns the downward deflections at mid-span and at the tip for the given moduli.
    ///
    /// # Errors
    ///
    /// Returns `temper_core::Error::InvalidParameter` (wrapped) for a modulus that is not
    /// positive and finite, and any error of the solve.
    pub fn deflections(&self, root_modulus: f64, tip_modulus: f64) -> Result<[f64; 2], Error> {
        let operator = TwoRegions {
            root: self.region(&self.root_cells, root_modulus)?,
            tip: self.region(&self.tip_cells, tip_modulus)?,
            tip_part: RefCell::new(vec![0.0; self.clamped.len()]),
        };
        let prescribed = vec![0.0; self.clamped.len()];
        let solution = solve_dirichlet(
            operator,
            &self.clamped,
            &prescribed,
            self.load.clone(),
            TOLERANCE,
        )?;

        Ok([
            -solution.values[self.mid_dof],
            -solution.values[self.tip_dof],
        ])
    }

    /// Returns the elasticity operator of one region with Young's modulus `modulus`.
    fn region<'a>(
        &'a self,
        cells: &'a [[u32; 3]],
        modulus: f64,
    ) -> Result<Elasticity<'a, f64, u32, 2, 3>, Error> {
        let material = LinearIsotropic::plane_stress(modulus, self.beam.poisson)?;

        Ok(Elasticity::new(
            MeshView::new(&self.mesh.nodes, cells)?,
            material,
        ))
    }
}

/// Splits the cells of `mesh` by the `x` coordinate of their centroid.
fn split_at_mid_span(mesh: &Mesh<2, 3>, mid_span: f64) -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let centroid_x = |cell: &[u32; 3]| -> f64 {
        cell.iter()
            .map(|&node| mesh.nodes[node as usize][0])
            .sum::<f64>()
            / 3.0
    };

    mesh.cells
        .iter()
        .partition(|cell| centroid_x(cell) < mid_span)
}

/// The sum of the elasticity operators of the two regions.
///
/// The regions share the nodes of the whole mesh and split its cells, so the sum is the
/// operator of the whole beam with a modulus per region.
struct TwoRegions<'a> {
    /// The operator of the root half.
    root: Elasticity<'a, f64, u32, 2, 3>,
    /// The operator of the tip half.
    tip: Elasticity<'a, f64, u32, 2, 3>,
    /// Room for the tip region's contribution to a product.
    ///
    /// Owned rather than taken from the caller's scratch, because the validation solve
    /// pipeline this example reuses sizes its workspace for scratch-free operators.
    tip_part: RefCell<Vec<f64>>,
}

impl LinearOperator<f64> for TwoRegions<'_> {
    fn dim(&self) -> usize {
        self.root.dim()
    }

    fn apply(&self, x: &[f64], out: &mut [f64], scratch: &mut [f64]) -> Result<(), Error> {
        let mut tip_part = self.tip_part.borrow_mut();

        self.root.apply(x, out, scratch)?;
        self.tip.apply(x, &mut tip_part, scratch)?;

        for (total, &part) in out.iter_mut().zip(tip_part.iter()) {
            *total += part;
        }

        Ok(())
    }
}

impl Diagonal<f64> for TwoRegions<'_> {
    fn diagonal(&self, out: &mut [f64]) -> Result<(), Error> {
        let mut tip_part = self.tip_part.borrow_mut();

        self.root.diagonal(out)?;
        self.tip.diagonal(&mut tip_part)?;

        for (total, &part) in out.iter_mut().zip(tip_part.iter()) {
            *total += part;
        }

        Ok(())
    }
}
