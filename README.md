# labeed

A model in the integers: two levels, the characters inside a word and the words between each other,
and a count table mixed into its logits.

The model is `src/bin/hier.rs`: the encoder, the attention and the matrix, the softmax, the count
mixture, and the runs the log's numbers come from, with one tensor read as a 2D slice, a 3D
contraction, a 4D composition and a 5D one. `src/lib.rs` is the crate root and holds its
documentation and nothing else. The crate is the model work that used to live in `sigha-app/Sigha`
as `crates/labeed`, moved out with its history; the commits are the ones that touched that path,
not a fresh copy.

There is no build-time width: `build.rs` and `LABEED_D` are gone. The block reads its width from `D` (32 when
unset) and the counts path carries none, so nothing in the tree is fixed by a build script.

The model's persistent state is a file the run names with `SAVE` and reads back with `LOAD`; the
tree carries none.

## The objective

Every change is judged by one number:

    J = H·N + (k/2)·log2(N)

H is bits a position, N the positions the price was taken over, and k the live cells of the store. H is the prediction cost, so lower H is more knowledge; the second term is what it takes to describe k free parameters at the resolution N positions can distinguish.

The run also prints the other estimate of that same term, `8V` with V the store in bytes, beside it as `J store`. The two are estimates of one cost and are never added: adding them would charge the model twice.

`specs/units.md` is the letter-by-letter table of what the binary prints, with one reference run quoted whole and its run line. The units there are the units of the printed line, not of this paragraph.

A change earns its place only if J falls. A model that lowers H by growing k more than the bits it saves is a loss, and so is one that shrinks k and pays for it in H.

Every model is a bet on N. A store of 8·V bits has to save 8·V/N bits a position to pay for itself, so an idea that loses on a 24 KB document can win on a gigabyte one. Quote the break-even N with the number, not the number alone.

## Build and test

```
cargo build
cargo test
```

The crate has no dependencies: `Cargo.lock` names `labeed` and nothing else. The three checks a
change has to keep true are `cargo build --all-targets --locked`, `cargo test --locked` and
`cargo clippy --all-targets --locked -- -D warnings`, and `.github/workflows/verify.yml` runs them
on every pull request and on main.

Both paths require their texts and default none: the counts path reads `CORPUS` and `EVAL`, and the
block's path reads those along with `PAIRS`, `TRAIN_OUT` and `EVAL_OUT`, printing one line and
exiting 2 if one is missing. A path under `/tmp` is not a corpus the tree can reproduce, so there is
no fallback to one. None of these files is in the repository, and no test reads one.
