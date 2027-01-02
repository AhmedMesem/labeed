# The laws

Three laws decide everything in this tree, and each one is arithmetic a test can call. `src/lib.rs` is where
they are functions; this file is where they are stated, with what each one prices.

## The state law

`J = N·H + 8·V + log2(M)`, in bits, and a change pays when

    ΔJ = N·ΔH + 8·ΔV + Δlog2(M) < 0,  i.e.  N > 8·ΔV/|ΔH|

`N` positions, `H` bits a position, `V` the store in bytes at eight bits each, `M` the states the read chose
among. The store's term is `8·V` by default and the code length of `src/code.rs` when a run asks for it
(`STORE_PRICE=coded`): a store written in fewer bits is worth fewer, and one whose code is dearer than its
bytes is still charged its bytes. One byte is worth `8/N` of a position: at `N = 10872` that is `0.0007358352` bits a position, which
is the `one byte` field on the `PRICE` line. A row of the map has to buy that much to earn its place.

It prices the whole tree: a weight, a row of a fact table, a rank-`r` adapter and a byte of a code are all
`8·ΔV` against the `N·ΔH` they buy. It is the definition of the value, so no model of its class can be
against it, and every other law here is a consequence of it rather than a second judge.

## The destiny law

The orbit of a deterministic map has a tail `μ` and a cycle `c`. The orbit written out costs `(μ + c)·n` bits
for an `n`-bit state; the map costs `8V + log2(M)`; the map is the cheaper description exactly when the orbit
is dearer.

It prices the depth: `(8V + log2 M)/n` is how many applications a store can afford before writing the states
out is cheaper than the map that produces them, and that division is where the chain's depth comes from. It
is the one falsifiable claim in this tree: a smaller map with the same orbit, or a program that prints the
orbit, would break it.

## The fewest-variables law

A variable is a row of the map and a row is bits in the store, so at equal `H` the model with fewer rows wins
at every `N`. Depth is not a row: the chain applies one map `T` times and the read chooses among `T + 1`
states, which costs `log2(T + 1)` bits and not another layer.

It prices a shape: two models that read the same text at the same `H` are not the same price, and the one
with fewer rows is cheaper before any text is read at all.

## The fourth name is not here

The dimensions law was withdrawn from this tree. `ρ ≥ λ₁/2` holds by definition, so no lattice can be
against `k ≤ 4`, and the spectral reading that seemed to confirm it sat `13.06` times under the bound, which
is a contradiction and not a measurement. A law no member of its class can be against is a definition, and
the definitions that price anything here are the three above.

## What was removed, and the number that removed it

A negative belongs here and not in the code. These were measured, lost, and are gone from the tree; the line
stays so the same idea does not come back without meeting the same number.

- **The natural gradient and its Fisher metric** (`src/geom.rs`, `src/bin/geom.rs`, `src/bin/geometry.rs`,
  `latent::train_natural`, and the `METRIC` switch that only fed them) - removed in #660. The step was
  `-eta·g/(sqrt(F) + eps)` with `F` the batch's own second moment. Over five seeds at the same budget it read
  `0.890` on held-out text against `0.878` for the plain step, and its best run (`0.751657`, `J` 122569.35) was
  beaten on the mean by a plain walk that needed nothing stored. The metric was 82944 bytes of state that could
  not go in `V`: a store that is not in the store is not a store.

- **A store priced from a parameter count** - removed in #656, #657, #658. `V` was `weights + scales`, a number
  derived from the shape. It is now the length of the shipped container: the payload, the store's header, and
  the container's own header, all of them counted because all of them are on disk. The arithmetic is the same
  and the argument is not.

## What a store is made of

Two measurements, so nobody derives them again.

- **Weights do not compress under a matcher.** LZ77 over the int8 store's 120870 bytes gives 121827 - a ratio of
  1.0079, longer than the file, because trained weights have no repeated substrings. That is not a null about
  compression; it is a statement that this is the wrong coder for this store.
- **Weights do compress under an entropy coder.** The same store's byte histogram has 252 distinct values and
  6.7996 bits a byte, an order-0 ceiling of 102734 bytes (0.85 of the file), and an order-0 Huffman code of
  104064 bytes, which is 16806 bytes and 134448 bits off `8V`. That was the byte-a-weight store; the companded
  six-bit store that replaced it (#668) reads 5.1700 bits a byte over 166 distinct values and 79749 packed.
  Heavy-tailed weights are skewed, not random, and a compander makes them more so.
- **Facts compress under a dictionary.** The fact table's flat store is 10490 bytes and its coded form 6214: a
  fact base is a different kind of store from a weight store, with a different price per byte, and `V` should
  be read with that in mind.

- **The checkpoint is not the store.** `memory.bin` is the working file: every weight as an `f64` and the
  optimiser's two moments, most of it not weights at all. It is scratch, it is never shipped, and it is never
  in `V`.

## The bounds framework, and what in it is measured

`J` is not a definition. It is an achievable code length, and it sits between two computable numbers. Each line
below is the formula, where it is stated, and the artifact the number came from - or the word that says no
number exists yet.

1. **The upper bound.** `J = N·H + 8·V + log2(M)` is a code that exists and is paid for: a model written down,
   and a text read against it. `LAWS.md:8`, `src/lib.rs:95` (`objective`). Measured on every `PRICE` line, e.g.
   `codelen` on `corpus/ckpt-a.txt` after the companded store became the default (#668):
   `STORE|transformer|H 0.382839|N 159744|V flat 79795 bytes|8V flat 638360.0000|J flat 699524.2974`.

2. **The lower bound.** `J_floor(b) = N·(H0 + dH_floor(b)) + 8·V(b)`, with
   `dH_floor(b) = sigma^2·2^(-2b)·2·pi·e·G` and `G = 1/12` for the cubic cell a per-tensor uniform scale is.
   `src/bin/grainfloor.rs`, the `GRAIN` line's `floor` column and the module page. Measured on
   `corpus/ckpt-a.txt`: floor `0.000000042242` at eight bits against the store's `0.000000223347`.

3. **`J >= J_floor`, and the gap is quantiser efficiency.** `src/bin/grainfloor.rs`, the `efficiency` column.
   Measured: measured over floor is `5.2873, 5.3266, 5.8926, 10.2768` at 8, 6, 4 and 2 bits - 1.20 to 1.68 bits a
   weight of headroom. The `J` form of the same ratio reads 1.0000 to 1.0112 because `8V` dominates `J` and the
   floor models only the distortion penalty on `H`, so the distortion ratio is the informative one.

4. **The quantiser and the entropy coder compete for the same redundancy, and it cannot be collected twice.**
   `src/bin/perchannel.rs`, the `BLOCK` lines. Measured (#665) on the byte-a-weight store: per-channel scaling
   moved it from `104064` to `118706` packed bytes *while halving distortion* - `5.2873` to `2.1552` - because a
   per-tensor scale leaves the byte histogram skewed and a finer scale flattens it, so Huffman hands back what
   the quantiser saved. This is the law that closes the grain question: a saving that shows up in distortion and not
   in the packed length is not a saving.

5. **The compander costs no bytes; a codebook costs `2^b` floats a tensor.** `src/bin/perchannel.rs:132`
   (`compand`), whose map is analytic and known to both ends. Measured for the compander (zero bytes, and the
   six-bit store lands at `79795` of `V` against the byte store's `104110`); **stated-not-measured** for the
   Lloyd-Max codebook -
   no codebook path is written in this tree, so its price is arithmetic and not a file.

6. **The symmetry law.** `L(G-invariant description) = L(free description) - log2|G|`; the hexagonal case gives
   `|G| = 6`, so `2.58` bits. **Stated-not-measured.** Nothing in this tree constructs a `G`-invariant description
   or a hexagonal cell, so the number is the formula's and no run produced it.

7. **The selection term.** `log2(M)`, one choice among `M` states. `src/lib.rs:95` (`objective`), pinned by
   `tests/laws.rs`. Measured where the term was wrong: #652 charged `M` instead of `log2(M)` in five lines and
   every `J` moved `14.7521` bits, which is `19 - log2(19)` at depth 18.

8. **The crossover.** `N* = 8·dV/dH`: the text length at which a bigger store's better `H` pays for its bytes.
   `src/lib.rs:103` (`threshold`), printed by `compare`'s `THRESHOLD` line. Measured on `corpus/held.txt`:
   `THRESHOLD|dV 120511 bytes|dH 0.477116 bits a bit|N pays 2020657|positions`.

Two of the eight are stated and not measured, and they are marked so rather than sitting in the list as if a run
had produced them. A law whose number has no artifact is a claim; the difference matters more here than anywhere,
because this section is what someone would check the tree against.
