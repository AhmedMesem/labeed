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
