# truss-bridge

A truss bridge designed by simulated annealing and judged by a finite element solve. This
is the example where the two halves of the workspace meet: `temper-san` changes the
discrete structure, `femto` computes how it carries the load. Neither crate depends on the
other; they are wired together here, at application level.

```sh
cargo test -p truss-bridge
cargo run --release -p truss-bridge --features std
cargo run --release -p truss-bridge --features std -- --svg > bridge.svg
cargo run --release -p truss-bridge --features std -- --seed 7 --steps 100000
```

![The best design of the documented run](bridge.svg)

Blue members are in tension, red ones in compression; line width follows the area,
opacity the utilization, dashed members are aluminium, and the gray dashes are the deformed
shape, exaggerated forty times.

## The problem

A 12 m span with five deck loads of 100 kN, a pin on the left and a roller on the right.
The *ground structure* is a 7 x 3 grid of joints, 2 m apart, with 56 candidate members:
every horizontal, vertical and both diagonals of every panel.

| | What the annealer decides |
|---|---|
| topology | whether each of the 56 candidate members exists |
| sections | for each member, one of six profiles: aluminium or steel, 10, 20 or 40 cm² |
| geometry | the position of each of the 14 joints above the deck, within ±0.75 m in 0.25 m steps |

Every design is scored by a static linear analysis. The pin-jointed truss is a matrix-free
`LinearOperator` with a `Diagonal`, the supports a `DofMask`, and the solve is `femto`'s
Jacobi-preconditioned conjugate gradient method, in fixed-size arrays. The energy is

```text
mass + compliance_weight × compliance + stress_penalty + connectivity_penalty
```

in kilograms: the mass of all present members, plus 0.1 kg per joule of compliance (the
work of the loads), plus 2 000 kg per unit of overstress (the summed relative excess of
member stresses over their allowable values), plus 5 000 kg per connectivity defect (a
loaded, supported or attached joint that is not connected to the pin).

A design that is a mechanism does not break the solve. Absent members keep a ten-thousandth
of the lightest profile's stiffness, so every stiffness matrix is positive definite, and a
mechanism comes out as a structure about ten thousand times too soft. The compliance term
prices it accordingly.

## Why it is apply-first

The energy change of a move is the difference of two stiffness solves, and the solver
reads the design it is given. So the move has to be made before it can be scored. `Bridge`
implements `TransactionalProblem` directly:

- `begin` applies the move, solves, scores the result into a second buffer and reports the
  delta. The work units it reports are the stiffness operator applications of the solve, so
  `Budget::WorkUnits` limits finite element work directly.
- `commit` swaps the candidate analysis in.
- `rollback` applies the inverse move. The current analysis was never touched.

Every solve starts from zero displacements and every design variable is discrete, so the
energy is a function of the design to the last bit. Deltas are exact, rollback is exact,
and restoring the best design reproduces its energy exactly.

## The documented run

`Settings::default()`: 40 000 proposals, geometric cooling from 200 kg to 0.5 kg, seed
2026, frames of at most 20 000 work units. About 0.8 s in a release build.

| | initial | best |
|---|---:|---:|
| mass (kg) | 4 141 | 492 |
| compliance (J) | 1 132 | 4 220 |
| overstress | 0 | 0 |
| connectivity defects | 0 | 0 |
| energy (kg) | 4 254 | 914 |
| members | 56 | 34 |
| peak displacement (mm) | 2.8 | 10.9 |

The run starts from the full ground structure in heavy steel and ends with a tied arch: a
compressed upper chord raised and curved by the joint moves, a deck in tension, and light
hangers and diagonals. Nine of the 34 members are steel, the most heavily loaded ones;
the rest is aluminium. The mass drops by 88 %, and the structure gives up stiffness for it,
as the weights ask. No member is overstressed: the steel members carry 65 to 88 % of their
allowable stress, the aluminium ones at most about half of theirs.

Other seeds land within 2 % of the same energy:

| seed | best energy (kg) | mass (kg) | compliance (J) | members |
|---:|---:|---:|---:|---:|
| 2026 | 913.8 | 491.8 | 4 220 | 34 |
| 1 | 917.8 | 475.3 | 4 426 | 34 |
| 2 | 926.5 | 456.5 | 4 700 | 37 |
| 3 | 925.9 | 462.4 | 4 636 | 38 |
| 4 | 912.9 | 459.4 | 4 535 | 38 |

Longer runs gain little: 100 000 and 300 000 proposals reach 906 to 918 kg. The designs
differ in their secondary members while the arch-and-tie layout is the same every time.
Some keep a lightly loaded member or two: removing one is a near-tie that the final
temperature no longer resolves.

Per run there are about 38 000 stiffness solves of 43 conjugate gradient iterations each.
That is fewer solves than proposals: a joint step that would leave its range is proposed as
a move that changes nothing, which costs no solve.

## Telemetry for a frontend

`Session::frame(&mut budget)` runs one frame and returns a `Frame`: plain data with the
step, current and best energy, temperature, accepts and rejects, new bests, FEM solves and
CG iterations, and the work units charged. `Session::frame_with` additionally hands every
decision to an `Observer`. For drawing, `view::members` lists the present members with
positions, profiles and stresses, and `Member::displaced` gives the deformed shape. Nothing
of this refers to an engine, so a Bevy or WebAssembly frontend can sit on top of the
library as it is:

```text
left:   view::members(session.best_design(), ..)       structure
right:  view::members(bridge.design(), bridge.response()) displacement and stress overlay
HUD:    Frame { energy, best_energy, temperature, accepted, rejected,
                fem_solves, fem_iterations, work_units }
```

The binary prints one row of these numbers every 20 frames.

## What the tests assert

| Property | Test |
|---|---|
| the truss operator is symmetric, its diagonal matches, rigid motions are force free | `truss::tests` |
| solved displacements balance the loads; reactions are half the load each | `supports_carry_the_whole_load` |
| compliance is twice the strain energy | `compliance_is_twice_the_strain_energy` |
| rollback restores design and analysis, on scrambled designs | `rollback_restores_design_and_analysis` |
| reported deltas are exact, cached energy equals a fresh analysis bit for bit | `reported_delta_is_the_exact_energy_difference`, `cached_energy_matches_a_fresh_analysis_bit_for_bit` |
| work units are the solver's operator applications | `work_reported_is_the_solver_work` |
| step and work budgets of any size take the same path | `frame_size_does_not_change_the_run` |
| no frame overdraws its budget; frame counters add up to the run | `work_budget_is_never_overdrawn`, `frames_add_up_to_the_run` |
| mechanisms and empty designs are priced, never NaN | `mechanisms::*` |
| the documented run ends sound, under 650 kg and 6 000 J | `documented_scenario_finds_a_light_sound_bridge` |

## What this is not

It is not a topology optimization solver. There are no sensitivities, no density filters
and no optimality criteria, and the result is a good design, not a proven optimum. The
example shows the hybrid: a stochastic search over discrete decisions, with a continuous
physical model as its judge. The library is `#![no_std]`, never allocates and has no
`unsafe` code; a run fits in about 7 kB of state.
