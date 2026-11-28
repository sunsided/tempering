# xpbd_scenes

Three scenes for `femto::xpbd`, the extended position-based dynamics backend of the `femto`
family:

- **Rope**: 40 rigid links pinned at one end, released horizontally.
- **Cloth**: 24 × 24 particles pinned at two corners, with stretch, shear and bending
  distance constraints of different compliance, run once without a budget and once with a
  per-frame work budget.
- **Soft body**: a 4 × 2 × 2 block of 96 tetrahedra with edge and volume constraints,
  dropped onto the ground with friction.

```sh
cargo run --release -p xpbd-scenes --features std
cargo test -p xpbd-scenes
```

## What the demo shows

Release build, one core, frames of 1/60 s:

| Scene | Result | Time per frame |
|---|---|---:|
| rope, 60 substeps | worst link 0.24 % off its length; 1.04 J of 1 s of falling dissipated, none gained | 127 µs |
| cloth, 15 substeps, unlimited (65 550 work units) | worst stretch 4.0 %, at rest after 4 s | 1.8 ms |
| cloth, budget 40 000 work units | 9 substeps per frame, worst stretch 9.6 %, still hangs and settles | 1.1 ms |
| soft body, 10 substeps | volume 0.9995 of rest, resting on the ground at 0.0000 m, speed 0 | 163 µs |

The budgeted cloth shows the degradation the solver is designed for. A frame always
advances by 1/60 s and never exceeds its budget, and the cost of a tight budget is
accuracy (more stretch), not time.

Stretch in the cloth concentrates at the two pinned corners, which carry the whole sheet.
Long rigid chains need many substeps, because a pinned end and many light particles are the
hard case for any Gauss-Seidel projection: at 20 substeps the rope's worst link is 3.9 %
off.
