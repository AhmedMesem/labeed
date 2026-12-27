# rutrix

A model in the integers: the Eisenstein ring, the state a byte is folded into, the lattice and
the gate circuit, and the corpus the measurements run on.

The whole engine is `src/hex.rs`. `src/train.rs` is the corpus and nothing else. The crate is the
model work that used to live in `sigha-app/Sigha` as `crates/rutrix`, moved out with its history;
the commits are the ones that touched that path, not a fresh copy.

The width `D` is fixed at build time by `build.rs` from `RUTRIX_D` (256 when unset).

`memory.bin`, the model's persistent state, is written where the process runs and is ignored.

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

`sigha-base` and `sigha-hash` come from `sigha-app/Sigha` as git dependencies pinned to one
revision, not as copies.
