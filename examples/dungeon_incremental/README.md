# dungeon_incremental

Places 32 rectangular rooms on a 128 × 128 grid by simulated annealing with `temper-sa`.
Moves translate a room, rotate it, or swap the roles of two rooms. The energy combines room
overlap, corridor distance, unreachable rooms, thematic adjacency and boundary violations.

The point of the example is incremental evaluation: a spatial bucket index and a cached
reachability mask let a proposal be scored from about 12 energy terms instead of 564, on
the untouched state. A full-energy oracle that reads no cache checks the bookkeeping, in
debug builds every 1024 proposals and in property tests for every move.

```sh
cargo run --release -p dungeon-incremental --features std   # seed 7, prints both layouts
cargo run --release -p dungeon-incremental --features std -- 42 500000   # seed, proposals
cargo test -p dungeon-incremental
cargo bench -p dungeon-incremental
```

Expected outcome, golden values, benchmark results and the design are in the crate
documentation (`src/lib.rs`).
