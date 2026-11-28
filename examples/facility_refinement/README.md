# facility_refinement

Places four depots for 60 customers on a 100 km × 100 km map, minimizing the
demand-weighted distance from every customer to the depot that serves it. The example shows
the hybrid of annealing and gradient refinement from `tempering_core::gradient`:

1. `tempering` anneals both halves of the problem with two moves: reassign a customer to
   another depot, or shift a depot by a step that shrinks with the temperature.
2. The best layout is restored, and `tempering_core::gradient::Refinement` runs L-BFGS on the eight
   depot coordinates with the assignment frozen, inside the map (box bounds).
3. Customers are moved to their nearest depot, and if any moved, the positions are refined
   again, up to ten rounds.

The placement implements `tempering::ReversibleProblem` for the moves and
`tempering_core::gradient::Parameterized` (value, analytic gradient, analytic Hessian-vector
product) for the positions; the tests check both against finite differences and the
annealing contract.

```sh
cargo run --release -p facility-refinement --features std   # three annealing budgets
cargo test -p facility-refinement
```

## What the demo shows

For seed 7 (costs in delivery-kilometres per week):

| Annealing proposals | Annealed | + refined | Evaluations | Annealing alone, same total |
|---:|---:|---:|---:|---:|
| 1 000 | 1012.60 | 948.85 | 186 | 1019.33 |
| 4 000 | 949.18 | 948.85 | 76 | 945.72 |
| 40 000 | 945.16 | 945.12 | 85 | 945.57 |

On a short budget the refinement is worth far more than the same work spent on more
proposals: 6.9 % lower cost, because annealing has left the positions rough and some
customers on the wrong depot. On a long budget annealing has already settled the
positions to within 0.005 % and refinement only makes them exactly stationary (projected
gradient below `1e-8`). The two refined costs, 948.85 and 945.12, are different local
minima: the assignment decides which basin the refinement ends in, and that is the part
annealing is for.
