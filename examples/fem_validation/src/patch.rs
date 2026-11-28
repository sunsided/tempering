//! Constant-strain patch tests.
//!
//! A patch test loads an irregular patch of elements so that the exact solution is a linear
//! displacement field, which linear elements can represent. A correct implementation
//! reproduces that field and its constant stress to rounding error, on any mesh. Anything
//! else points to a mistake in the element, in assembly or in the treatment of boundary
//! conditions.
//!
//! Two variants are implemented:
//!
//! - [`displacement_patch`]: the linear field is prescribed on the whole boundary and the
//!   interior nodes must follow it. Runs on every element: triangles, quadrilaterals,
//!   tetrahedra and hexahedra, linear and quadratic, on meshes whose interior nodes, the
//!   midside nodes included, are moved off the grid.
//! - [`traction_patch`]: a uniaxial traction is applied on one side with the minimal
//!   supports, so that the Neumann load path is tested as well.

use alloc::vec;
use alloc::vec::Vec;

use femto_core::Error;
use femto_core::element::{Edge2, Element, ElementNodes};
use femto_core::kernel::load;
use femto_core::material::{LinearIsotropic, small_strain};
use femto_core::mesh::MeshView;
use femto_core::quadrature::line;
use femto_solve::matrix_free::Elasticity;

use crate::Path;
use crate::grid::{
    Mesh, hexahedra, quadratic_tetrahedra, quadratic_triangles, quadrilaterals, rectangle,
    right_edges, serendipity_quadrilaterals, unit_cube,
};
use crate::solve::{Assembled, Solution, solve_dirichlet};

/// Relative residual at which the linear solves of the patch tests stop.
pub const SOLVER_TOLERANCE: f64 = 1e-14;

/// How far a patch test result is from the exact linear solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchResult {
    /// Largest absolute error of any displacement component at any node.
    pub displacement_error: f64,
    /// Largest absolute error of any stress component in any cell.
    pub stress_error: f64,
    /// Conjugate gradient iterations.
    pub iterations: u32,
}

/// Returns `true` if a coordinate lies on an end of the unit interval, up to rounding.
fn on_boundary(coordinate: f64) -> bool {
    coordinate.abs() < 1e-12 || (coordinate - 1.0).abs() < 1e-12
}

/// A 4 x 4 triangulation of the unit square whose interior nodes are moved off the grid.
#[must_use]
pub fn triangle_patch() -> Mesh<2, 3> {
    let mut mesh = rectangle(4, 4, 1.0, 1.0);
    mesh.distort(0.06, is_interior);

    mesh
}

/// A 3 x 3 x 3 tetrahedral mesh of the unit cube whose interior nodes are moved off the
/// grid.
#[must_use]
pub fn tetrahedron_patch() -> Mesh<3, 4> {
    let mut mesh = unit_cube(3);
    mesh.distort(0.07, is_interior);

    mesh
}

/// A 4 x 4 quadrilateral mesh of the unit square whose interior nodes are moved off the
/// grid, so that no cell is a parallelogram.
#[must_use]
pub fn quadrilateral_patch() -> Mesh<2, 4> {
    let mut mesh = quadrilaterals(4, 4, 1.0, 1.0);
    mesh.distort(0.06, is_interior);

    mesh
}

/// A 3 x 3 x 3 hexahedral mesh of the unit cube with distorted interior nodes.
#[must_use]
pub fn hexahedron_patch() -> Mesh<3, 8> {
    let mut mesh = hexahedra(3);
    mesh.distort(0.07, is_interior);

    mesh
}

/// The quadratic version of [`triangle_patch`], with its interior midside nodes moved off
/// the edge midpoints, so that interior edges are curved.
#[must_use]
pub fn quadratic_triangle_patch() -> Mesh<2, 6> {
    let mut mesh = quadratic_triangles(&triangle_patch());
    mesh.distort(0.015, is_interior);

    mesh
}

/// The serendipity version of [`quadrilateral_patch`], with curved interior edges.
#[must_use]
pub fn serendipity_patch() -> Mesh<2, 8> {
    let mut mesh = serendipity_quadrilaterals(&quadrilateral_patch());
    mesh.distort(0.008, is_interior);

    mesh
}

/// The quadratic version of [`tetrahedron_patch`], with straight edges.
///
/// Its edges stay straight because the four-point stiffness rule of
/// [`Tet10`](femto_core::element::Tet10) integrates `det(J) * grad(N)` exactly only on
/// straight-sided cells. On curved ten-node tetrahedra that term is cubic, and the patch
/// test holds to the accuracy of the rule instead of to rounding; see
/// [`curved_tetrahedron_patch`].
#[must_use]
pub fn quadratic_tetrahedron_patch() -> Mesh<3, 10> {
    quadratic_tetrahedra(&tetrahedron_patch())
}

/// [`quadratic_tetrahedron_patch`] with its interior nodes moved again, which curves the
/// interior edges. Patch test errors on it are quadrature errors, of order `1e-7` here.
#[must_use]
pub fn curved_tetrahedron_patch() -> Mesh<3, 10> {
    let mut mesh = quadratic_tetrahedron_patch();
    mesh.distort(0.012, is_interior);

    mesh
}

/// Returns `true` for a node strictly inside the unit box.
fn is_interior<const D: usize>(node: &[f64; D]) -> bool {
    !node.iter().any(|&c| on_boundary(c))
}

/// Solves an elasticity problem on `mesh` through the requested operator path.
fn solve_elasticity<const D: usize, const N: usize>(
    mesh: &MeshView<'_, f64, u32, D, N>,
    material: &LinearIsotropic<f64>,
    constrained: &[bool],
    prescribed: &[f64],
    load: Vec<f64>,
    path: Path,
) -> Result<Solution, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N>,
{
    match path {
        Path::Assembled => {
            let matrix = Assembled::elasticity(mesh, material)?;

            solve_dirichlet(
                matrix.view(),
                constrained,
                prescribed,
                load,
                SOLVER_TOLERANCE,
            )
        }
        Path::MatrixFree => solve_dirichlet(
            Elasticity::new(*mesh, *material),
            constrained,
            prescribed,
            load,
            SOLVER_TOLERANCE,
        ),
    }
}

/// Compares a computed displacement field and its stresses with an exact linear field.
fn compare<const D: usize, const N: usize>(
    mesh: &MeshView<'_, f64, u32, D, N>,
    material: &LinearIsotropic<f64>,
    solution: &Solution,
    exact_displacement: impl Fn(&[f64; D]) -> [f64; D],
    exact_stress: &[[f64; D]; D],
) -> Result<PatchResult, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N>,
{
    let mut displacement_error = 0.0_f64;
    let mut stress_error = 0.0_f64;

    for (node, computed) in mesh.nodes().iter().zip(solution.values.chunks_exact(D)) {
        for (value, expected) in computed.iter().zip(exact_displacement(node)) {
            displacement_error = displacement_error.max((value - expected).abs());
        }
    }

    for cell in 0..mesh.cell_count() {
        let displacements = mesh.gather::<D>(cell, &solution.values)?;
        let element = mesh.element(cell)?;

        for point in <[[f64; D]; N] as ElementNodes<f64, D, N>>::Element::stiffness_rule().as_ref()
        {
            let gradient = element
                .evaluate(point.position)?
                .vector_gradient(&displacements);
            let stress = material.stress(&small_strain(&gradient));

            for (value, expected) in stress.iter().flatten().zip(exact_stress.iter().flatten()) {
                stress_error = stress_error.max((value - expected).abs());
            }
        }
    }

    Ok(PatchResult {
        displacement_error,
        stress_error,
        iterations: solution.stats.iterations,
    })
}

/// Runs the displacement patch test on `mesh`, a mesh of the unit box.
///
/// The displacement `u(x) = gradient * x + offset` is prescribed at every node on the
/// boundary of the box. The result reports how well the interior nodes and the element
/// stresses match that field.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve.
pub fn displacement_patch<const D: usize, const N: usize>(
    mesh: &Mesh<D, N>,
    material: &LinearIsotropic<f64>,
    gradient: &[[f64; D]; D],
    offset: &[f64; D],
    path: Path,
) -> Result<PatchResult, Error>
where
    [[f64; D]; N]: ElementNodes<f64, D, N>,
{
    let view = mesh.view();
    let exact = |node: &[f64; D]| -> [f64; D] {
        core::array::from_fn(|i| {
            offset[i]
                + gradient[i]
                    .iter()
                    .zip(node)
                    .map(|(g, x)| g * x)
                    .sum::<f64>()
        })
    };
    let prescribed: Vec<f64> = mesh.nodes.iter().flat_map(exact).collect();
    let constrained: Vec<bool> = mesh
        .nodes
        .iter()
        .flat_map(|node| [node.iter().any(|&c| on_boundary(c)); D])
        .collect();
    let load = vec![0.0; prescribed.len()];

    let solution = solve_elasticity(&view, material, &constrained, &prescribed, load, path)?;
    let exact_stress = material.stress(&small_strain(gradient));

    compare(&view, material, &solution, exact, &exact_stress)
}

/// The geometry and loading of the traction patch test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tension {
    /// Young's modulus of the plate.
    pub young: f64,
    /// Poisson's ratio of the plate.
    pub poisson: f64,
    /// Uniaxial stress applied on the side `x = 2`, positive in tension.
    pub stress: f64,
}

/// Runs the traction patch test: a `2 x 1` plate in plane stress, pulled along `x`.
///
/// The side `x = 0` is held in `x`, the origin additionally in `y`, and the side `x = 2`
/// carries the traction `(stress, 0)` as a Neumann load. The exact solution is the uniaxial
/// state `sigma_xx = stress`, with `u_x = stress * x / E` and `u_y = -nu * stress * y / E`.
///
/// # Errors
///
/// Returns any error of assembly or of the linear solve.
pub fn traction_patch(tension: Tension, path: Path) -> Result<PatchResult, Error> {
    let (nx, ny) = (4, 3);
    let mut mesh = rectangle(nx, ny, 2.0, 1.0);
    mesh.distort(0.05, |[x, y]| !(on_boundary(*x / 2.0) || on_boundary(*y)));
    let view = mesh.view();
    let material = LinearIsotropic::plane_stress(tension.young, tension.poisson)?;
    let constrained: Vec<bool> = mesh
        .nodes
        .iter()
        .flat_map(|[x, y]| [x.abs() < 1e-12, x.abs() < 1e-12 && y.abs() < 1e-12])
        .collect();
    let prescribed = vec![0.0; constrained.len()];
    let load = traction_load(&mesh, &right_edges(nx, ny), [tension.stress, 0.0])?;

    let solution = solve_elasticity(&view, &material, &constrained, &prescribed, load, path)?;
    let strain = tension.stress / tension.young;
    let exact = |[x, y]: &[f64; 2]| [strain * x, -tension.poisson * strain * y];

    compare(
        &view,
        &material,
        &solution,
        exact,
        &[[tension.stress, 0.0], [0.0, 0.0]],
    )
}

/// Integrates a constant traction over boundary edges into a global load vector with two
/// degrees of freedom per node.
///
/// # Errors
///
/// Returns [`Error::InvalidStructure`] if an edge refers to a node that does not exist and
/// [`Error::DegenerateElement`] for an edge of zero length.
pub fn traction_load(
    mesh: &Mesh<2, 3>,
    edges: &[[u32; 2]],
    traction: [f64; 2],
) -> Result<Vec<f64>, Error> {
    let boundary = MeshView::new(&mesh.nodes, edges)?;
    let rule = line::degree1::<f64>();
    let mut global = vec![0.0; mesh.nodes.len() * 2];
    let mut local = [[0.0; 2]; 2];

    for edge in 0..boundary.cell_count() {
        load::vector(
            &Edge2::new(boundary.vertices(edge))?,
            &rule,
            |_| traction,
            &mut local,
        );
        boundary.scatter_add(edge, &local, &mut global)?;
    }

    Ok(global)
}
