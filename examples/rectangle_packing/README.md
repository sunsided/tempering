# Rectangle packing

Packs 64 rectangles into a fixed 1024 x 1024 texture atlas with `temper-san`.

- **Moves:** translate, rotate, swap.
- **Penalties:** overlap between rectangles, overflow past the atlas edge.
- **Objective:** area of the origin-anchored bounding box.

A move changes one or two rectangles. Its effect on the energy is computed from their grid
neighbors (overlap), from the rectangles themselves (overflow) and from the three largest
tracked edges (bounding box): 11 energy terms per proposal on average, where a full
evaluation visits 2081. The solver is `#![no_std]`, never allocates and never clones the
layout.

## Run it

```sh
# Anneal and print the result with a picture of the atlas. Arguments: [SEED] [STEPS].
cargo run --release -p rectangle-packing --features std --bin pack

# Compare full-copy, in-place-full and in-place-delta evaluation on the same run.
cargo bench -p rectangle-packing

# Oracle equivalence, golden seed, documented outcome and the allocation count.
cargo test -p rectangle-packing --all-features
```

## Expected outcome

Seed 2026, exact and reproducible on every target. The rectangles cover 337,472 square
pixels in total.

|                                | overlap | overflow | bounding area | fill of the box |
|--------------------------------|--------:|---------:|--------------:|----------------:|
| initial, scattered             |  48,404 |   41,408 |     1,265,301 |             n/a |
| best after 300,000 proposals   |       0 |        0 |       423,078 |          79.8 % |
| best after 2,000,000 proposals |       0 |        0 |       370,840 |          91.0 % |

Two million proposals take about half a second on a desktop core. Other seeds end between
90 % and 93 % fill.

Benchmark on the machine the example was written on (300,000 proposals per strategy, all
three take the identical annealing path):

| strategy                    | ns/proposal | energy terms/proposal | heap bytes/proposal |
|-----------------------------|------------:|----------------------:|--------------------:|
| full copy + full evaluation |        3811 |                  2081 |                   0 |
| in place + full evaluation  |        3860 |                  2081 |                   0 |
| in place + delta evaluation |         220 |                    11 |                   0 |

The crate documentation (`cargo doc -p rectangle-packing --open`) explains the caches.
