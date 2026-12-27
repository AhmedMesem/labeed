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

## The harnesses

The numbers in the working note are produced by these binaries. Each takes its corpora as paths -
the texts are not in the repository - and each carries a test that runs a small inline text and
asserts the value it prints, so a change that moves a number breaks the build rather than the
record.

| binary | what it prints |
| --- | --- |
| `mi` | the mutual information of the next byte with each context byte, the joint, and the leave-one-out sum |
| `walk` | the same document priced by the adapting walk, the frozen walk and the packed table |
| `letters` | the prune threshold and, per letter, the rows that end in it and what they earn |
| `prefix` | what a table built on a prefix of a document reads the whole document at |
| `fits` | the context growth exponent and the fits on an order sweep |
| `chars` | bytes, characters, bytes a character and distinct characters of a document |
| `mixture` | the four-register mixture and its held-out slices, with the proportions |
| `scale` | a network at any vocabulary, window, width and step count, priced per register; `SAVE_WEIGHTS` writes the trained weights to the path given verbatim and truncates it, and writes nothing when the variable is unset, and `LOAD_WEIGHTS` reads them back instead of training |
| `combine` | the table and the network on the same positions: both alone, the gate and the mix |
| `quant` | the same trained network in f64, int8 and binary: bits a byte, V in bytes, and the crossover |
| `gf2` | a net whose forward pass and fitting are both in GF(2): the affine part, the conjunctions, and what each earns |
| `describe` | what the trained weights would cost as a description: distinct values, the dictionary, the entropy, and exact repeats |

The corpora are paths on the machine the note was written on; the command behind each figure is
written beside it.
