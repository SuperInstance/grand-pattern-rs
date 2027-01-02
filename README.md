# Grand Pattern

Learns what is normal for a stream of readings and tells you how surprising each new one
is. Several watchers, called rooms, can pass what they have seen to each other.

The crate is called `grand-pattern`; this repository is `grand-pattern-rs`. No dependencies.

## Quick start

```toml
[dependencies]
grand-pattern = "0.2"
```

```rust
use grand_pattern::{Embedding, Room};

let mut room = Room::new("engine");

// A reading is 8 numbers. Here: temperature and revs, the rest unused.
let normal = Embedding([0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
let odd = Embedding([0.7, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

for t in 0..10 {
    room.tick(t as f64, 0, normal.clone()); // time, sensor number, reading
}

// tick returns the surprise: how far the reading is from what the room expected.
let usual = room.tick(10.0, 0, normal.clone());
let surprise = room.tick(11.0, 0, odd);
assert!(usual < 0.01);
assert!(surprise > 2.0);
```

The first readings are always surprising, because the room has nothing to compare them
with. Ignore the first few. `cargo run --example spot_the_odd_one` shows it on a longer run.

## Rooms that talk

```rust
use grand_pattern::{CellularGraph, Embedding, Room};

let mut a = Room::new("bow");
let mut b = Room::new("stern");
let reading = Embedding([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
a.tick(0.0, 0, reading.clone());

let heard = CellularGraph::murmur(&a, &mut b); // the stern hears the bow's average
assert_eq!(heard, reading);
assert_eq!(b.perception_db.len(), 1);
```

## How it works

- **A room keeps two lists**: what it saw (`perception_db`) and what it expected at that
  moment (`prediction_db`). One entry goes into each per tick, so they stay the same length.
  `balance_check()` tests that.
- **It expects** the average of all it has seen, plus the last change in that average. The
  average is in `vibe.position`, the change in `vibe.velocity`.
- **Surprise** is the straight-line distance between the two. Scale your eight numbers so
  that a difference of 1 matters about equally in each.
- **The lists grow** with every tick. Call `gc` now and then: it merges entries that are
  close together, weakens all of them, and drops the weak ones.
- **The average moves slowly** once there are many entries. This suits "what is usual here",
  not fast-changing signals.

## API

| Call | Result |
|---|---|
| `Embedding([f64; 8])`, `Embedding::zero()` | a reading; also `.add`, `.sub`, `.scale`, `.norm`, `.euclidean_dist`, `.cosine_similarity` |
| `Room::new(id)` | an empty room |
| `.tick(time, sensor_id, reading)` | the surprise, `f64`. NaN, with nothing stored, if a number in the reading is not finite. `sensor_id` is not used yet |
| `.predict()` | what the room expects next |
| `gc(&mut room, merge_distance, decay, min_strength)` | a `GCReport`: how many were `merged`, `decayed` and `pruned`. `decay` of 0.9 keeps 90% |
| `CellularGraph::new()`, `.add_room(room)`, `.add_edge(from, to, 0)` | rooms joined by one-way links. The last number is a label of your own |
| `.tick_through_graph(time, sensor_id, reading)` | gives every room the reading, then passes averages along the links |
| `.find_room(id)` | `Option<&mut Room>` |
| `CellularGraph::murmur(&from, &mut to)` | one room tells another its average; returns it |
| `CellularGraph::cross_room_correlation(&a, &b)` | how alike two rooms' averages are, -1 to 1 |

## Where it fits

- [grand-pattern-core](https://github.com/SuperInstance/grand-pattern-core) is the same idea with parts you can swap.
- [grand-pattern-topology](https://github.com/SuperInstance/grand-pattern-topology) tests which way of linking rooms works best.
- [flux-perception](https://github.com/SuperInstance/flux-perception) combines several sensors into one value. Use it first if your sensors measure the same thing.
- [newest-only](https://github.com/SuperInstance/newest-only) keeps old readings out before they reach a room.

See [CHANGELOG.md](CHANGELOG.md) for changes.

## License

MIT
