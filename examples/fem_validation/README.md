# fem-validation

The validation suite of `temper-fem-core` and `temper-fem-solve`: problems with known
answers, solved through both the assembled and the matrix-free operator path.

```sh
cargo test -p fem-validation --all-features
cargo run --release -p fem-validation --features std --bin heat_tri
cargo run --release -p fem-validation --features std --bin cantilever
```

Both binaries print CSV instead of a table when called with `--csv`:

```sh
cargo run --release -p fem-validation --features std --bin heat_tri -- --csv > heat_tri.csv
cargo run --release -p fem-validation --features std --bin cantilever -- --csv > cantilever.csv
```

## Patch tests

A distorted patch of elements is loaded so that the exact solution is a linear displacement
field. Linear elements can represent it, so the discrete solution has to match to rounding
error. The tests run on triangles (plane stress) and tetrahedra, with prescribed boundary
displacements, and on triangles with a traction applied as a Neumann load.

| Test | Displacement error | Stress error |
|---|---|---|
| displacement patch, `Tri3` | below `1e-12` | below `1e-9` (stress scale 1 to 10) |
| displacement patch, `Tet4` | below `1e-12` | below `1e-9` |
| traction patch, `Tri3` | below `1e-11` | below `1e-8` (applied stress 10) |

## `heat_tri`: manufactured solution

`-laplace(u) = f` on the unit square with `u = sin(pi x) sin(pi y)`, zero on the boundary,
and `f = 2 pi^2 u`. Linear triangles must converge at second order in the L2 norm and at
first order in the gradient. Observed, identical for the assembled and the matrix-free
operator:

| n | nodes | L2 error | rate | gradient error | rate |
|---:|---:|---:|---:|---:|---:|
| 4 | 25 | 7.3834e-2 | | 7.9759e-1 | |
| 8 | 81 | 1.9122e-2 | 1.95 | 4.0808e-1 | 0.97 |
| 16 | 289 | 4.8228e-3 | 1.99 | 2.0522e-1 | 0.99 |
| 32 | 1089 | 1.2084e-3 | 2.00 | 1.0276e-1 | 1.00 |
| 64 | 4225 | 3.0225e-4 | 2.00 | 5.1398e-2 | 1.00 |
| 128 | 16641 | 7.5574e-5 | 2.00 | 2.5701e-2 | 1.00 |

The tests assert rates in `[1.9, 2.1]` and `[0.95, 1.05]`, a relative solver residual of at
most `1e-12`, and the errors of the 16 x 16 row.

The conjugate gradient solver needs only two or three iterations here. That is a property of
the problem, not of the solver: on a uniform mesh the right-hand side is almost an
eigenvector of the discrete operator. The cantilever is the problem that makes the solver
work.

## `cantilever`: beam in plane stress

A beam of length 8 and height 1, clamped at one end, with a unit shear force on the other.
`E = 1000`, `nu = 0.3`. The tip deflection is compared with Euler-Bernoulli (2.048) and
Timoshenko (2.07296) beam theory.

| ny | nx | dofs | tip deflection | ratio to Timoshenko | CG iterations |
|---:|---:|---:|---:|---:|---:|
| 2 | 16 | 102 | 1.293008 | 0.6237 | 50 |
| 4 | 32 | 330 | 1.795011 | 0.8659 | 129 |
| 8 | 64 | 1170 | 1.991372 | 0.9606 | 257 |
| 16 | 128 | 4386 | 2.048109 | 0.9880 | 518 |
| 32 | 256 | 16962 | 2.063029 | 0.9952 | 1075 |

Beam theory is a reference here, not ground truth. It assumes plane cross-sections and knows
nothing about the fully clamped wall, so the two-dimensional solution is not expected to hit
the Timoshenko number exactly. What the tests assert is that the deflection rises
monotonically under refinement, that the gap closes by more than a factor of 2.5 per
refinement, and that the 16-cell mesh is within 1.5 percent.

Linear triangles are stiff in bending, which is why the coarse meshes are far off. The
iteration counts double with every refinement, as expected for Jacobi-preconditioned
conjugate gradients on a second-order problem.

## What is not validated here

Non-linear materials, dynamics, and anything on curved or adaptively refined meshes. The
meshes are structured grids of boxes; there is no mesher in this repository.
