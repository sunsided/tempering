# pd_cantilever

A soft cantilever of 30 tetrahedra (1.0 m × 0.2 m × 0.2 m, E = 2 MPa, ρ = 1000 kg/m³),
clamped at one end and released under gravity, simulated with `femto::pd` (projective
dynamics) and checked against `femto::dynamics`.

The as-rigid-as-possible energy `k/2 |F − R|²` of a `femto::pd::Strain` is exactly the
corotational energy `μ |S − I|²` of `femto::dynamics` with `μ = k/2` and Poisson's ratio
zero. So the static equilibrium that Newton's method finds is also the rest state that
projective dynamics must settle into. The clamp is a Dirichlet mask for Newton and stiff
pins (10⁹ N/m) for projective dynamics.

```sh
cargo run --release -p pd-cantilever --features std
cargo test -p pd-cantilever
```

## What the demo shows

Release build, frames of 1/60 s, at most 10 conjugate gradient steps per global solve:

| Iterations per frame | Tip at 0.25 s | Tip after 5 s | vs Newton (0.049582 m) | Time per frame |
|---:|---:|---:|---:|---:|
| 2 | 0.06731 m | 0.049588 m | +0.013 % | 26 µs |
| 5 | 0.07505 m | 0.049588 m | +0.012 % | 65 µs |
| 10 | 0.06996 m | 0.049588 m | +0.011 % | 129 µs |
| 20 | 0.06530 m | 0.049588 m | +0.011 % | 261 µs |
| 40 | 0.06356 m | 0.049588 m | +0.011 % | 517 µs |

- **The rest state is exact at every iteration count.** The remaining 0.011 % comes from
  the compliance of the pins against Newton's exact clamp. A tight frame budget (a quarter
  of the full cost, so 4 iterations per frame) reaches the same rest state.
- **The motion is not.** With few iterations the first swing is wrong by up to 18 %, and it
  converges as iterations are added. Projective dynamics trades transient accuracy for a
  step that cannot fail.
- **Where the iterate starts matters.** Each step starts its global solves from `x + h v`,
  not from the inertial target `x + h v + h² g` of the original method. With global solves
  cut short at 10 conjugate gradient steps, starting from the target left the rest state
  0.15 % too stiff. Starting from `x + h v` makes the truncation harmless at rest. A
  tolerance relative to the right-hand side was worse still, 3.8 %, because the pin forces
  dominate its norm. The force tolerance is therefore absolute, in newtons.
