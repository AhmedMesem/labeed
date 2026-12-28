# rutrix

A model in the integers: the Eisenstein ring, the state a byte is folded into, the lattice and
the gate circuit, and the corpus the measurements run on.

The model is `src/bin/rutrix.rs`: the encoder, the attention and the matrix, the softmax, and the runs
the log's numbers come from; `src/bin/block/mod.rs` is the block it grew, one tensor read as a 2D
slice, a 3D contraction, a 4D composition and a 5D one. `src/lib.rs` is the crate root and holds its
documentation and nothing else. The crate is the model work that used to live in `sigha-app/Sigha`
as `crates/rutrix`, moved out with its history; the commits are the ones that touched that path,
not a fresh copy.

The width `D` is fixed at build time by `build.rs` from `RUTRIX_D` (256 when unset).

The model's persistent state is a file the run names with `SAVE` and reads back with `LOAD`; the
tree carries none.

## The objective

Every change is judged by one number:

    J = H·N + 8·V

H is bits per byte on the data, N the bytes of data, V the bytes of model. H is the prediction cost, so lower H is more knowledge; V is the cost of stating the model, at eight bits a byte. The multiplier is not a tuned weight - it is the unit conversion from bytes to bits, and it is fixed.

A change earns its place only if J falls. A model that lowers H by growing V more than the bits it saves is a loss, and so is one that shrinks V and pays for it in H.

Every model is a bet on N. A table of V bytes has to save 8·V/N bits a byte to pay for itself, so an idea that loses on a 24 KB document can win on a gigabyte one. Quote the break-even N with the number, not the number alone.

## Build and test

```
cargo build
cargo test
```

The crate has no dependencies: `Cargo.lock` names `rutrix` and nothing else. The three checks a
change has to keep true are `cargo build --all-targets --locked`, `cargo test --locked` and
`cargo clippy --all-targets --locked -- -D warnings`, and `.github/workflows/verify.yml` runs them
on every pull request and on main.

The model's path reads two texts, `CORPUS` (default `/tmp/corpus/slice24.txt`) and `EVAL` (default
`/tmp/corpus/w100k24.txt`); the block's path has no default and requires `CORPUS` and `EVAL` along
with `PAIRS`, `TRAIN_OUT` and `EVAL_OUT`, printing one line and exiting 2 if one is missing. None of
these files is in the repository, and no test reads one.
