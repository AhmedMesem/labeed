# labeed

One law and one model. `src/lib.rs` carries the laws as arithmetic, `src/latent.rs` is the model, and
`src/step.rs` is the macro that turns one declaration into the code, the price line and the test that has
to agree with it.

The tree that was here before 1 January is in the history at `fe11946`, and the model before that one at
`b343ed2`. The crate came out of `sigha-app/Sigha` as `crates/rutrix` and was renamed `labeed`: `a1fe9d0`
says where it came from and `357be9f` is the rename. What is here now is a rewrite, and the history it
replaced is kept because a record is what makes a rewrite checkable.

## The laws

**The state law** (قانون الحالة). `J = N·H + 8·V + log2(M)`, in bits, and a change pays when

    ΔJ = N·ΔH + 8·ΔV + Δlog2(M) < 0,  i.e.  N > 8·ΔV/|ΔH|

`N` positions, `H` bits a position, `V` the store in bytes at eight bits each, `M` the states the read
chose among. One byte is worth `8/N` of a position: at `N = 10872` that is `0.0007358352` bits a position,
which is the `one byte` field on the `PRICE` line. A row of the map has to buy that much to earn its place.

**The destiny law** (قانون المصير). The orbit of a deterministic map has a tail `μ` and a cycle `c`. The
orbit written out costs `(μ + c)·n` bits for an `n`-bit state; the map costs `8V + log2(M)`; the map is the
cheaper description exactly when the orbit is dearer. It is the one falsifiable claim here: a smaller map
with the same orbit, or a program that prints the orbit, would break it.

**The fewest-variables law** (أقل متغيرات). A variable is a row of the map and a row is bits in the store,
so at equal `H` the model with fewer rows wins at every `N`. Depth is not a row: the chain applies one map
`T` times and the read chooses among `T + 1` states, which costs `log2(T + 1)` bits and not another layer.

**قانون الأبعاد is not here.** It was withdrawn from this tree: `ρ ≥ λ₁/2` holds by definition, so no
lattice can be against `k ≤ 4`, and the spectral reading that seemed to confirm it sat `13.06` times under
the bound, which is a contradiction and not a measurement. A law no member of its class can be against is
a definition, and the definitions that price anything here are the three above.

## The model

A latent chain. The state is `h`, `n = d·b` bits (`d = 16` values of `b = 8` bits), and one application is

    h ← h + η·(tanh(W·h + b) − h)

with `η = 0.1` fixed: a step that replaces the state forgets the text, and at `η = 0.5` the chain reaches
the map's own fixed point in a few applications and predicts the marginal. The read is attention over the
chain's own trajectory, in the residual stream:

    c = W·h_T + Σ_s A_s·(W·h_s),   A = softmax((W·h_T)·(W·h_s)/√d)
    p(bit = 1) = sigmoid(u·c)

So the sequence the transformer attends over is its own reasoning and not the text, and the depth is
`(8V + log2 M)/n = 18` at `d = 16`: a division of bits by bits, and not a number anyone chose. Past it the
states written out are cheaper than the map that produces them, which is the same statement as the map not
paying for itself.

The store is `W` (`d²`), `b` (`d`), `u` (`d`) and `η` (1): `V = 289` bytes, `8V = 2312` bits, and every
weight is a byte at `1/8` grain. Nothing in the model counts.

## The declarations, and the counter on the code

`step!` takes one declaration - the formula, the variables it reads, the law it answers to, the function
that says what it pays and the function that measures what it earns - and writes the module, the `STEP`
line and the check. There are three: the chain, the attention and the readout. Their pays add up to
`8V + log2 M`, which is `J`'s model term and not a fourth number, and a test holds that sum.

**The confidence counter is on the code, and it is in bits.** Each declaration's confidence is
`earns − pays`, measured by ablation: the chain against a chain of no applications, the attention against
reading the last state alone, the readout against a coin. A declaration that names no measurement does not
build. A balance that comes out negative is printed as `loses` rather than hidden, because a finding is
what the line is for.

## The run

    cargo run --release --bin latent

It reads `TEXT` (falling back to `tests/line/text.txt`, which is a fixture and not a corpus) and prints one
block of lines. The block below is one run of it at `fe11946` with the tree dirty, `D=16`, `SEED=11`,
`EPOCHS=200`, `RATE=0.5`, `CLIP=1`:

    TRAIN|positions 10872|one epoch reads 3624 (stride 3)|epochs 200|rate 0.5|clip 1|
          H before 1.132672|H trained 0.732293|H after 0.798973|bits a position|measured
    STEP|chain|pays 2184.0000|earns 28910.5120|balance 26726.5120|holds|...
    STEP|attention|pays 4.2479|earns 29.8640|balance 25.6161|holds|...
    STEP|readout|pays 128.0000|earns 2185.5699|balance 2057.5699|holds|...
    PRICE|H 0.798973|N 10872|8V 2312.0000|log2M 4.2479|J 11002.6781 bits|
          J per position 1.012020|one byte 0.0007358352 bits a position|computed

`H after` is the model at the grain the store is written at, and `H trained` is the same weights before
they were rounded to a byte, so the two together say what the quantisation costs. The fixture is 1361
bytes, so `H = 0.799` is about the arithmetic and not about the model: the corpus this tree is for is the
owner's and is not in the repository.

## Build and test

    cargo build --all-targets --locked
    cargo test --locked
    cargo clippy --all-targets --locked -- -D warnings

The crate has no dependencies: `Cargo.lock` names `labeed` and nothing else. `.github/workflows/verify.yml`
runs the three on every pull request and on main, and refuses a suite that ran no tests.

## The one rule a merge keeps

**Nothing merges before `build, suite, clippy` and `the identity the commits carry` are `success` on the
same sha that is being merged.** Not `in_progress`, not "it will probably pass", not "I built it locally":
`success` on that sha. The branch protection on `main` requires both checks and refuses a merge while
either is running, and the rule is written here because a rule that is not written is a rule that gets
remembered differently every time.
