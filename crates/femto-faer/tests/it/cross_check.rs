//! Sparse Cholesky and LU agree with CG and Jacobi-PCG on finite element systems.

use femto_core::boundary::DofMask;
use femto_core::material::LinearIsotropic;
use femto_core::operator::Constrained;
use femto_faer::{Cholesky, Lu};
use femto_solve::CsrView;
use femto_solve::preconditioner::{Identity, Jacobi};

use crate::support::{
    Assembled, apply, assert_all_close, constrained_rhs, solve_cg, unit_cube, unit_square,
};

/// A constrained system together with its solution by all four solvers.
struct Solutions {
    /// Right-hand side of the constrained system.
    rhs: Vec<f64>,
    /// Sparse Cholesky.
    cholesky: Vec<f64>,
    /// Sparse LU.
    lu: Vec<f64>,
    /// Conjugate gradients without preconditioner.
    cg: Vec<f64>,
    /// Conjugate gradients with the Jacobi preconditioner.
    pcg: Vec<f64>,
}

/// Solves `matrix` under `mask` with every solver, for prescribed values and a load.
fn solve_all(
    matrix: &CsrView<'_, f64>,
    mask: DofMask<'_>,
    prescribed: &[f64],
    load: &[f64],
) -> Solutions {
    let rhs = constrained_rhs(matrix, mask, prescribed, load);
    let operator = Constrained::new(matrix, mask).unwrap();
    let mut diagonal = vec![0.0; rhs.len()];
    let jacobi = Jacobi::new(&operator, &mut diagonal).unwrap();

    let mut cholesky = rhs.clone();
    Cholesky::constrained(matrix, mask)
        .unwrap()
        .solve_in_place(&mut cholesky)
        .unwrap();
    let mut lu = rhs.clone();
    Lu::constrained(matrix, mask)
        .unwrap()
        .solve_in_place(&mut lu)
        .unwrap();

    Solutions {
        cg: solve_cg(&operator, &Identity, &rhs),
        pcg: solve_cg(&operator, &jacobi, &rhs),
        rhs,
        cholesky,
        lu,
    }
}

impl Solutions {
    /// Asserts that all four solutions agree within `tolerance`.
    #[track_caller]
    fn assert_agree(&self, tolerance: f64) {
        assert_all_close(&self.cholesky, &self.cg, tolerance);
        assert_all_close(&self.cholesky, &self.pcg, tolerance);
        assert_all_close(&self.cholesky, &self.lu, tolerance);
    }
}

/// Heat conduction on the unit square: the linear field `u = 1 + 2x - y` is prescribed on
/// the boundary, and every solver reproduces it in the interior.
#[test]
fn diffusion_patch_test_agrees_across_solvers() {
    let (nodes, cells) = unit_square(8);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let on_boundary = |node: &[f64; 2]| node.iter().any(|&c| c == 0.0 || (c - 1.0).abs() < 1e-12);
    let flags: Vec<bool> = nodes.iter().map(on_boundary).collect();
    let exact: Vec<f64> = nodes.iter().map(|[x, y]| 1.0 + 2.0 * x - y).collect();

    let solutions = solve_all(
        &assembled.view(),
        DofMask::new(&flags),
        &exact,
        &vec![0.0; nodes.len()],
    );

    solutions.assert_agree(1e-10);
    assert_all_close(&solutions.cholesky, &exact, 1e-12);
}

/// A loaded diffusion problem with homogeneous boundary values: all solvers agree, and the
/// direct solution satisfies the constrained system to rounding.
#[test]
fn loaded_diffusion_agrees_across_solvers() {
    let (nodes, cells) = unit_square(12);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let matrix = assembled.view();
    let flags: Vec<bool> = nodes.iter().map(|node| node[1] == 0.0).collect();
    let mask = DofMask::new(&flags);
    let load: Vec<f64> = nodes.iter().map(|[x, y]| 0.01 * (1.0 + x * y)).collect();

    let solutions = solve_all(&matrix, mask, &vec![0.0; nodes.len()], &load);
    let residual = apply(
        &Constrained::new(&matrix, mask).unwrap(),
        &solutions.cholesky,
    );

    solutions.assert_agree(1e-9);
    assert_all_close(&residual, &solutions.rhs, 1e-13);
}

/// A cube of tetrahedra clamped at its bottom and loaded sideways at its top: elasticity
/// with three degrees of freedom per node agrees across solvers.
#[test]
fn clamped_elastic_cube_agrees_across_solvers() {
    let (nodes, cells) = unit_cube(3);
    let material = LinearIsotropic::from_young_poisson(1.0, 0.3).unwrap();
    let assembled = Assembled::elasticity(&nodes, &cells, &material);
    let flags: Vec<bool> = nodes.iter().flat_map(|node| [node[2] == 0.0; 3]).collect();
    let load: Vec<f64> = nodes
        .iter()
        .flat_map(|node| [if node[2] > 0.99 { 0.01 } else { 0.0 }, 0.0, 0.0])
        .collect();

    let solutions = solve_all(
        &assembled.view(),
        DofMask::new(&flags),
        &vec![0.0; load.len()],
        &load,
    );

    solutions.assert_agree(1e-8);
    assert!(solutions.cholesky.iter().any(|&u| u.abs() > 1e-3));
}

/// One factorization serves several right-hand sides.
#[test]
fn factorization_is_reusable() {
    let (nodes, cells) = unit_square(5);
    let assembled = Assembled::diffusion(&nodes, &cells);
    let matrix = assembled.view();
    let flags: Vec<bool> = nodes.iter().map(|node| node[0] == 0.0).collect();
    let mask = DofMask::new(&flags);
    let operator = Constrained::new(&matrix, mask).unwrap();
    let factor = Cholesky::constrained(&matrix, mask).unwrap();

    for seed in 1..4_u32 {
        let load: Vec<f64> = (0..nodes.len())
            .map(|i| f64::from(u32::try_from(i).unwrap() * seed % 5) - 2.0)
            .collect();
        let rhs = constrained_rhs(&matrix, mask, &vec![0.0; nodes.len()], &load);
        let mut x = rhs.clone();

        factor.solve_in_place(&mut x).unwrap();

        assert_eq!(factor.dim(), nodes.len());
        assert_all_close(&x, &solve_cg(&operator, &Identity, &rhs), 1e-10);
    }
}

/// Single precision works end to end.
#[test]
fn single_precision_solves() {
    let matrix = CsrView::new(
        &[0_u16, 2, 5, 7],
        &[0, 1, 0, 1, 2, 1, 2],
        &[2.0_f32, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
    )
    .unwrap();
    let mut x = [1.0_f32, 0.0, 1.0];

    Cholesky::new(&matrix)
        .unwrap()
        .solve_in_place(&mut x)
        .unwrap();

    for (entry, expected) in x.iter().zip([1.0_f32, 1.0, 1.0]) {
        assert!((entry - expected).abs() < 1e-5);
    }
}

/// LU solves a matrix that is neither symmetric nor positive definite.
#[test]
fn lu_solves_a_nonsymmetric_system() {
    // [ 0  2  0 ]
    // [ 1  1  0 ]
    // [ 0 -3  4 ]
    let matrix = CsrView::new(
        &[0_u32, 1, 3, 5],
        &[1, 0, 1, 1, 2],
        &[2.0_f64, 1.0, 1.0, -3.0, 4.0],
    )
    .unwrap();
    let expected = [1.0, -2.0, 0.5];
    let mut x = apply(&matrix, &expected);

    Lu::new(&matrix).unwrap().solve_in_place(&mut x).unwrap();

    assert_all_close(&x, &expected, 1e-14);
}
