# soft-body-tet

A soft cantilever of tetrahedra, simulated with `femto::dynamics`: a bar of
2 m x 0.5 m x 0.5 m (Young's modulus 100 kPa, Poisson's ratio 0.4, 100 kg/m³) is clamped at
one end and released under gravity. It sags far outside the range of linear elasticity,
swings, and is slowly damped.

```sh
cargo test -p soft-body-tet
cargo run --release -p soft-body-tet --features std
cargo run --release -p soft-body-tet --features std -- --csv > soft_body.csv
```

The material is Stable Neo-Hookean (Smith, de Goes and Kim, "Stable Neo-Hookean Flesh
Simulation", ACM Transactions on Graphics 37(2), 2018); the corotational model can be
selected with `Model::corotational()`. Time stepping is implicit Euler at 60 steps per
second. Every step is one minimization, solved by Newton's method with matrix-free
conjugate gradients, and nothing in the solver stack allocates.

## The documented scenario

81 nodes, 192 tetrahedra, two seconds of motion:

| time (s) | tip drop (m) | elastic energy (J) | kinetic energy (J) | smallest volume ratio | Newton steps |
|---:|---:|---:|---:|---:|---:|
| 0.167 | 0.178 | 10.3 | 24.7 | 0.973 | 3 |
| 0.333 | 0.522 | 68.7 | 27.6 | 0.931 | 3 |
| 0.500 | 0.720 | 128.4 | 4.2 | 0.895 | 3 |
| 0.667 | 0.667 | 111.5 | 7.2 | 0.890 | 3 |
| 1.000 | 0.258 | 18.1 | 8.1 | 0.955 | 3 |
| 1.500 | 0.489 | 61.3 | 7.0 | 0.933 | 3 |
| 2.000 | 0.432 | 48.6 | 3.8 | 0.924 | 3 |

The bar swings around its static equilibrium, a tip drop of 0.426 m. No cell comes close to
inverting.

The binary hands the integrator at most 40 sweeps over the elements per call, the way a
frame loop would. The 120 time steps take 20 873 sweeps in 598 calls, and the motion is
bit-identical to a run without a budget.

## Preconditioning

The conjugate gradient solve inside every Newton step is Jacobi preconditioned by default:
the diagonal of the tangent is evaluated once per time step and reused for all of its
Newton steps. Measured over the 120 time steps of the scenario, release build:

| cubes through the thickness | sweeps per step, plain | sweeps per step, Jacobi | saved | run time, plain | run time, Jacobi |
|---:|---:|---:|---:|---:|---:|
| 1 | 98 | 89 | 10 % | 0.05 s | 0.05 s |
| 2 | 236 | 174 | 26 % | 0.94 s | 0.69 s |
| 3 | 357 | 258 | 28 % | 4.8 s | 3.6 s |
| 4 | 455 | 341 | 25 % | 14.4 s | 11.2 s |

Both variants produce the same motion to the tolerance of the Newton solves. The diagonal
costs twelve stress differentials per cell where a tangent application costs one; it is
budgeted as a single sweep and its real cost is included in the run times.

Jacobi preconditioning removes the effect of unevenly scaled rows, here the lighter and
softer boundary nodes. It does not change how the iteration count grows with mesh
refinement; that would take a multilevel method.

## What the tests assert

| Property | Test | Result |
|---|---|---|
| rest state is force free | `rest_state_is_force_free` | energy and forces below `1e-9` |
| internal forces balance | `internal_forces_balance_in_motion`, `large_rotations_…` | resultant below `1e-9` of the largest nodal force |
| energy finite under large rotations | `large_rotations_keep_energy_finite_and_forces_balanced` | twists up to a full turn, both models |
| no inversion in the scenario | `documented_scenario_stays_well_behaved` | volume ratio above 0.8, at most 6 Newton steps |
| convergence under time step refinement | `trajectory_converges_under_time_step_refinement` | see below |
| convergence under mesh refinement | `equilibrium_converges_under_mesh_refinement` | see below |
| damped motion ends in the static equilibrium | `damped_motion_settles_at_the_equilibrium` | tip within `1e-4` m |
| frame budgets do not change the motion | `frame_budget_does_not_change_the_motion` | bit-identical positions, equal work |

### Time step refinement

Tip drop after 0.5 s on the coarsest mesh:

| steps | implicit Euler | trapezoidal (Newmark) |
|---:|---:|---:|
| 15 | 0.3140 | |
| 30 | 0.3318 | |
| 60 | 0.3436 | 0.3585 |
| 120 | 0.3505 | 0.3582 |

Implicit Euler approaches the limit at first order, with its numerical damping shrinking as
the step does. The trapezoidal rule is already converged to three digits at 60 steps.

### Mesh refinement

Static tip drop:

| cubes through the thickness | nodes | tip drop (m) |
|---:|---:|---:|
| 1 | 20 | 0.2147 |
| 2 | 81 | 0.4262 |
| 3 | 208 | 0.5724 |

Linear tetrahedra are much too stiff in bending on coarse meshes, more so for nearly
incompressible materials. The deflection grows with every refinement and the increments
shrink, but three cubes through the thickness are not a converged answer. For a game that
is a tuning matter: a coarse mesh behaves like a stiffer material. For engineering
accuracy it means finer meshes or higher-order elements, which this crate family does not
have yet.
