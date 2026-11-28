# truss-bridge

A truss bridge designed by simulated annealing and judged by a finite element solve. This
is the example where the two halves of the workspace meet: `tempering` changes the
discrete structure, `femto` computes how it carries the load. Neither crate depends on the
other; they are wired together here, at application level.

```sh
cargo test -p truss-bridge
cargo run --release -p truss-bridge --features std
cargo run --release -p truss-bridge --features std -- --svg > bridge.svg
cargo run --release -p truss-bridge --features std -- --seed 7 --steps 100000
cargo run --release -p truss-bridge --features std -- --compare
```

![The refined best design of the documented run](bridge.svg)

Blue members are in tension, red ones in compression; line width follows the area,
opacity the utilization, dashed members are aluminium, and the gray dashes are the deformed
shape, exaggerated forty times. The drawing shows the design after the joint refinement
described below.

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

## Refining the joints after annealing

Annealing moves a joint in quarter-meter steps, and at the end of a run it rarely moves one
at all. `refine::refine` takes the best design, freezes its topology and sections, and
treats the 28 coordinates of the joints above the deck as continuous. The energy is then a
smooth function of those coordinates, and `tempering_core::gradient`'s bounded L-BFGS minimizes it
inside the same ±0.75 m boxes the annealer uses. Joints that no member touches stay put.

The gradient is analytic: mass is a sum of lengths; compliance is self-adjoint, so its
gradient needs only the displacements of the solve that gave the value; the stress penalty
takes one adjoint solve while a member is overstressed. Both are checked against central
differences in the unit tests. One evaluation costs one stiffness solve, about 45 work
units, the same unit `Budget::WorkUnits` counts during annealing.

With the default 100 evaluations, the documented run goes from 913.8 kg to 908.4 kg of
energy for 4 698 work units, 0.28 % of the 1.69 million the annealing spent. Mass moves
from 491.8 to 491.0 kg; most of the gain is compliance, 4 220 J down to 4 174 J.

`--compare` runs eight seeds. *Longer anneal* is annealing alone with as many more
proposals as the refinement's work would buy; *half + refined* anneals 20 000 proposals
and then refines.

| seed | annealed energy / mass | + refined energy / mass | longer anneal energy / mass | half + refined energy / mass |
|---:|---:|---:|---:|---:|
| 2026 | 913.8 / 491.8 | 908.4 / 491.0 | 916.0 / 501.3 | 926.7 / 472.5 |
| 1 | 917.8 / 475.3 | 908.9 / 470.8 | 908.8 / 461.0 | 922.1 / 503.5 |
| 2 | 926.5 / 456.5 | 919.1 / 461.1 | 934.0 / 474.8 | 927.6 / 496.3 |
| 3 | 925.9 / 462.4 | 917.0 / 458.9 | 916.1 / 471.7 | 944.5 / 500.8 |
| 4 | 912.9 / 459.4 | 909.5 / 460.6 | 919.8 / 472.7 | 910.3 / 464.1 |
| 5 | 925.2 / 489.6 | 913.8 / 491.3 | 918.3 / 504.4 | 915.3 / 479.4 |
| 6 | 929.1 / 447.2 | 921.6 / 456.7 | 927.7 / 485.3 | 917.3 / 486.6 |
| 7 | 929.8 / 503.2 | 922.6 / 502.9 | 921.8 / 476.2 | 913.3 / 478.9 |
| mean | 922.6 / 473.2 | 915.1 / 474.2 | 920.3 / 480.9 | 922.1 / 485.3 |
| work | 100 % | 100.3 to 100.5 % | same as + refined | 48 to 52 % |

What this shows:

- The refinement lowers the energy on every seed, by 3.4 to 11.4 kg, 7.5 kg on average
  (0.8 %), for 0.3 to 0.5 % more work.
- It does not save mass. Mass moves between -4.5 and +9.5 kg, +1 kg on average: with a
  compliance weight of 0.1 kg/J, moving a joint to stiffen the structure is worth more than
  moving it to shorten members, and the refinement follows the weights.
- Spending the same work on more annealing proposals changes the result by about as much
  as changing the seed, ±10 kg, and 2.3 kg better on average. Annealing at the final
  temperature from the best design for the same work found nothing in seven of eight seeds
  in a separate probe.
- Half the annealing plus refinement matches full annealing on average, 922.1 against
  922.6 kg, at half the work, though with a wider spread between seeds.

Most of the gain comes early: on the documented run 25 evaluations give 3.0 kg, 100 give
5.4 kg, and running to convergence (about 900 steps) gives 7.7 kg. Many joints end on the
edge of their box, so the box size, not the optimizer, limits what is left.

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
| energy gradient of the joints matches central differences, with and without overstress | `refine::tests` |
| refinement lowers the annealed energy, stays sound and in the boxes, costs under 5 % of the annealing | `refine::*` |

## What this is not

It is not a topology optimization solver. Sensitivities are used only for the joint
positions after annealing; there are no density filters and no optimality criteria, and the result is a good design, not a proven optimum. The
example shows the hybrid: a stochastic search over discrete decisions, with a continuous
physical model as its judge. The library is `#![no_std]`, never allocates and has no
`unsafe` code; a run fits in about 7 kB of state.
