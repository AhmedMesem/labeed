# rutrix

A model in the integers: the Eisenstein ring, the state a byte is folded into, the lattice and
the gate circuit, and the corpus the measurements run on.

The whole engine is `src/hex.rs`. `src/train.rs` is the corpus and nothing else. The crate is the
model work that used to live in `sigha-app/Sigha` as `crates/rutrix`, moved out with its history;
the commits are the ones that touched that path, not a fresh copy.

The width `D` is fixed at build time by `build.rs` from `RUTRIX_D` (256 when unset).

`memory.bin`, the model's persistent state, is written where the process runs and is ignored.

## Build and test

```
cargo build
cargo test
```

`sigha-base` and `sigha-hash` come from `sigha-app/Sigha` as git dependencies pinned to one
revision, not as copies.
