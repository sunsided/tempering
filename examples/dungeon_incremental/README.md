# dungeon_incremental

Places 32 rectangular rooms on a 128 × 128 grid by simulated annealing with `temper-san`.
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

## Reading the demo output

The demo prints the layout before and after annealing, then a summary.

**The maps.** One character is one grid column and two grid rows, so each map is 128
characters wide and 64 lines tall. A letter is room floor and tells the role: `E` entrance,
`B` boss, `T` treasury, `S` shrine, `L` library, `A` armory, `K` barracks, `c` cell. `.` is
free space and `#` is floor claimed by more than one room. The first map is full of `#`;
the second should have none. Corridors are not drawn: rooms that are connected in the graph
end up next to each other.

**The summary.**

```text
 initial: energy   9958 | overlap   417 | outside    0 | corridors 1821 | unreachable 30 | thematic   -5
    best: energy   -132 | overlap     0 | outside    0 | corridors   54 | unreachable  0 | thematic  -60
200000 proposals, 23271 accepted (6531 uphill), best after 168313
12.4 energy terms per proposal; a full evaluation visits 564
453 ns per proposal, layout is valid
```

| Field | Meaning |
|---|---|
| `energy` | The weighted total the annealer minimizes: 8 × overlap + 8 × outside + 2 × corridors + 100 × unreachable + 4 × thematic. Lower is better; it can go below zero because good neighbors earn a bonus. |
| `overlap` | Cells shared by two rooms, each room including one cell of wall. Must be 0. |
| `outside` | Room cells that stick out of the grid. Must be 0. |
| `corridors` | Total length of all 36 corridors in cells. 0 would mean every connected pair touches. |
| `unreachable` | Rooms with no path to the entrance over corridors of at most 10 cells. Must be 0. |
| `thematic` | Sum of role affinities over all pairs of rooms within 4 cells. Negative is good, for example treasury next to boss. |
| `proposals` | Moves tried. `accepted` were applied, and `uphill` of those made the layout worse, which is how annealing escapes dead ends. |
| `best after` | The proposal after which the best layout was found. The run continues to the end and then restores that layout. |
| `energy terms per proposal` | How many terms the delta evaluation looked at on average, against the 564 a full evaluation needs. This is the point of the example. |
| `ns per proposal` | Wall-clock time of the whole run divided by the proposals. The only line that differs between runs and machines. |
| `layout is valid` | `valid` if overlap, outside and unreachable are all 0. The process exits with a failure code otherwise. |

Everything except the timing is identical on every run with the same seed.

Expected outcome, golden values, benchmark results and the design are in the crate
documentation (`src/lib.rs`).
