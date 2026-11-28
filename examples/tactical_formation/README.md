# tactical-formation

Positions a squad of twelve units (two snipers, a medic, nine riflemen) on a 24 × 24 tile
map with walls and four enemy positions. Threat, cover and line of sight are precomputed
per tile once; the squad then moves in continuous coordinates.

```sh
cargo run --release -p tactical-formation --features std -- 1
```

The objective weighs exposure (threat, halved in cover, doubled for the medic), a line of
sight to at least one enemy for every shooter, standoff distance for snipers, spacing of at
least two tiles, cohesion around the squad's centre, a central medic, and no unit inside a
wall.

## What it shows

- **Continuous moves from the library.** `temper_san::moves::Nudges` perturbs one of the 24
  coordinates by a Gaussian step whose size follows the temperature
  (`Step::cooled(T₀, 0.5)`) and reflects at the map edges, which keeps the kernel
  symmetric. `temper_san::moves::Swaps` exchanges two units, which moves roles rather than
  bodies.
- **Incremental evaluation with running sums.** A nudge visits the unit's own fields, its
  eleven pairs and the squad's position sums: 15 terms instead of the roughly 80 of a full
  evaluation. A swap visits six: the set of positions does not change, so spacing and
  cohesion do not either.
- **Frame budgets.** The demo anneals 60 000 proposals in slices of 1 500 work units, one
  slice per frame, and the tests check that the result is bit for bit the one of a single
  call.
- **A second method.** `temper_san::methods::BasinHopping` runs the same problem with Cauchy
  kicks and small Gaussian descents.
