//! What the FEM pipeline costs, stage by stage.
//!
//! The other benchmarks of the workspace measure annealing. This one covers the finite
//! element side, so the nightly regression job notices when a kernel or the solver slows
//! down:
//!
//! 1. `element`: one element stiffness matrix, for diffusion on a triangle and elasticity on
//!    a tetrahedron. This is the inner loop of assembly and of every matrix-free product.
//! 2. `assemble`: the sparsity pattern and the CSR matrix of the Poisson problem.
//! 3. `apply`: one product with the assembled and with the matrix-free operator.
//! 4. `solve`: the manufactured heat problem of [`heat`], solved with Jacobi-PCG on both
//!    operator paths, from mesh to converged solution.
//!
//! ```text
//! cargo bench -p fem-validation
//! ```

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fem_validation::grid::{rectangle, unit_cube};
use fem_validation::solve::Assembled;
use fem_validation::{Path, heat};
use femto_core::element::{Tet4, Tri3};
use femto_core::kernel::{diffusion, elasticity};
use femto_core::material::LinearIsotropic;
use femto_core::operator::LinearOperator;
use femto_solve::matrix_free::Diffusion;

/// Intervals per side of the Poisson meshes: 2 * 64^2 triangles, 4 225 nodes.
const INTERVALS: usize = 64;

/// Measures one element stiffness matrix of each kind.
fn element(c: &mut Criterion) {
    let mut group = c.benchmark_group("element");
    let triangle = Tri3::new([[0.0, 0.0], [1.0, 0.1], [0.2, 0.9]]).expect("well shaped");
    let tetrahedron = Tet4::new([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.1],
        [0.1, 1.0, 0.0],
        [0.0, 0.2, 1.0],
    ])
    .expect("well shaped");
    let material = LinearIsotropic::from_young_poisson(200.0, 0.3).expect("stable");

    group.bench_function("diffusion_tri3", |b| {
        let mut out = [[0.0; 3]; 3];

        b.iter(|| diffusion::stiffness(black_box(&triangle), 1.0, &mut out));
    });
    group.bench_function("elasticity_tet4", |b| {
        let mut out = [[[[0.0; 3]; 3]; 4]; 4];

        b.iter(|| elasticity::stiffness(black_box(&tetrahedron), &material, &mut out));
    });
    group.finish();
}

/// Measures pattern construction and assembly of the Poisson matrix.
fn assemble(c: &mut Criterion) {
    let mut group = c.benchmark_group("assemble");
    let square = rectangle(INTERVALS, INTERVALS, 1.0, 1.0);
    let cube = unit_cube(8);

    group.throughput(Throughput::Elements(square.cells.len() as u64));
    group.bench_function("diffusion_tri3", |b| {
        b.iter(|| Assembled::diffusion(black_box(&square.view())).expect("valid mesh"));
    });

    let material = LinearIsotropic::from_young_poisson(200.0, 0.3).expect("stable");

    group.throughput(Throughput::Elements(cube.cells.len() as u64));
    group.bench_function("elasticity_tet4", |b| {
        b.iter(|| Assembled::elasticity(black_box(&cube.view()), &material).expect("valid mesh"));
    });
    group.finish();
}

/// Measures one operator product on each path.
fn apply(c: &mut Criterion) {
    let mut group = c.benchmark_group("apply");
    let mesh = rectangle(INTERVALS, INTERVALS, 1.0, 1.0);
    let view = mesh.view();
    let matrix = Assembled::diffusion(&view).expect("valid mesh");
    let free = Diffusion::new(view, 1.0);
    let x: Vec<f64> = (0..mesh.nodes.len())
        .map(|i| f64::from(u8::try_from(i % 7).expect("a remainder of seven fits")))
        .collect();
    let mut out = vec![0.0; x.len()];

    group.throughput(Throughput::Elements(x.len() as u64));
    group.bench_function("assembled", |b| {
        b.iter(|| matrix.view().apply(black_box(&x), &mut out, &mut []));
    });
    group.bench_function("matrix_free", |b| {
        b.iter(|| free.apply(black_box(&x), &mut out, &mut []));
    });
    group.finish();
}

/// Measures complete solves of the manufactured heat problem.
fn solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("solve");
    group.sample_size(20);

    for path in [Path::Assembled, Path::MatrixFree] {
        group.bench_with_input(
            BenchmarkId::new("heat", format!("{path:?}")),
            &path,
            |b, &path| {
                b.iter(|| heat::solve(black_box(32), path).expect("converges"));
            },
        );
    }

    group.finish();
}

criterion_group!(benches, element, assemble, apply, solve);
criterion_main!(benches);
