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
  104064 bytes, which is 16806 bytes and 134448 bits off `8V`. Heavy-tailed weights are skewed, not random.
- **Facts compress under a dictionary.** The fact table's flat store is 10490 bytes and its coded form 6214: a
  fact base is a different kind of store from a weight store, with a different price per byte, and `V` should
  be read with that in mind.

- **The checkpoint is not the store.** `memory.bin` is the working file: every weight as an `f64` and the
  optimiser's two moments, most of it not weights at all. It is scratch, it is never shipped, and it is never
  in `V`.
