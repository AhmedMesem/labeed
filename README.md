# labeed

Two models and one number. The first is a **wiring**: `src/lib.rs` carries a state of `72` bits - eight
gates, each an operation and two sources, and one bit of confidence each - and `src/bin/flip.rs`
searches it one legal flip at a time with `J` measured on the text at every node. The second is the
**weights**: `src/net.rs` is a network with one hidden layer that reads nine numbers - the four, the
difference of each to the target, and the step - and says which variable, which direction and how many
times, and `src/bin/net.rs` runs it on the tasks.
`src/scorer.rs` scores a state and a move as one number with no row per move. Both models are priced by
the same `J` (`objective` in `src/lib.rs`).

The model that was here before 1 January - the two-level transformer with a count in its logits, and
every number it printed - is in the history at `b343ed2f36b850a228f44c96eaf8cf5a8689d6f3`. The crate
came out of `sigha-app/Sigha` as `crates/rutrix` and was renamed `labeed`: `a1fe9d0` is the commit that
says where it came from, the oldest commit here is `7509f49` on 27 December and its message still names
that path, the split rewrote the paths to the repository root, and `357be9f` on 31 December is the
rename. The history came with the crate and is not a fresh copy.

## The wiring

`State` is a `u128`. Bit `o * 8 + k` is set when output `o` reads context bit `k`, and bits `64..72`
are the eight outputs' confidence. A gate is `Gate { op, a, b, sharp }` and its operation is one of
`OPS`: `xor`, `and`, `or` and `coin`. `coin` is the one that is not a function of the context - it
gives both bits a half, which is what a model that knows nothing says, and it is what makes a uniform
model expressible and its price exactly eight bits a byte. `chance` turns a gate and a context into the
chance of the bit, `bit_cost` prices the bit that came, and the eight costs add up to
`-log2 P(the byte that came)` under the product the gates describe.

A move flips one of the seventy-two bits, and `legal` refuses the flips that leave a context bit unread,
so every state the search can reach is a model. `rule_bytes()` is nine bytes: the store is the state,
and there is no table to carry. `flip` is UCT over those flips with no rollouts - a node's value is `J`
measured on the text, which is the same arithmetic the decision is made on - and the reward of a move is
`J(parent) - J(child)`. It stops when no legal flip lowers `J`, and a run that ends under the counted
bigram's `J` says so on its last line and keeps searching.

## The weights

`src/net.rs` is the model that chooses. Input `[x0, x1, x2, x3, o0-x0, o1-x1, o2-x2, o3-x3, k]`: the four
numbers, the difference of each to the target, and the step, all divided by eight so a run on bigger numbers
cannot swamp the weights. One hidden layer of `HIDDEN` units with `tanh`, and two heads: `DIRS` scores for
the variable and the direction, `REPEATS` scores for how many times. A weight is one byte of value - `BITS`
bits at `GRAIN` steps - and the file does not write the same byte twice: it carries the magic `LBDW`, the
mask of what is still carried, one table of the distinct values in the file, and a place in that table for
every number, at the bits a place takes. After the model's own numbers it may carry the scorer's section -
the magic `LBDS`, the three bytes of its shape, and that section's places in the same table - so one file
holds both what the search learned and the order it learned it in. The table comes last and one byte after
it is the xor of everything before, so a file that arrived with a byte out of place is refused instead of
read.

A chain is a sequence of actions and it is a chain because running it lands on the output: `run` applies
it, `reaches` says whether it lands, and `cost` prices it. `NORM_CEILING` and `SHARE_CEILING` are the
projection on the second layer that keeps one move from holding more than half of the prior; they are
projections and not terms in the price, and every line prints the one it ran under.

## The objective

Every change is judged by one number:

    J = price + 8·V + log2(M)

`price` is the answer's own cost: the steps of the chain plus the number of variables it touched. `V`
is the model's size in bytes - one byte for every weight and every bias - and `8·V` is what those
bytes cost in bits. `M` is the actions the search tried, so `log2(M)` is what it cost to name the one
it picked out of the ones it looked at.

The same function prices the wiring: `price_rule` gives `H·N` on the text, `rule_bytes()` gives the
nine bytes of store, and `M` is the flips the round measured - the node carries its own `M` so the
number a round prints is the number the search compared on.

The model is one model and it is paid for once. A single problem prints `J-PROBLEM`, with the whole
model on that one problem, because that is what the problem costs if it is the only one. The set
prints `J-CUMULATIVE`:

    J-CUMULATIVE = Σ price + 8·V + Σ log2(M)

The weights are counted once for all of it, and that is the number a change is judged by: a model
that is worth carrying earns its size back over the problems it answers.

A change earns its place only if J falls. A model that answers shorter by carrying more weights is a
loss when the weights are counted, and a model that answers dearer by carrying fewer is a loss when
the answers are counted.

Every model is a bet on how many problems it will be asked. A store of `8·V` bits has to save `8·V`
bits of answers to pay for itself, so the number of problems a model is carried across belongs beside
the number it printed, not left out of it.

## The tasks, and their numbers

`CONTRIBUTING.md` carries the measurements: the tree, the book and the source with three seeds and a
range each, the cats task, the units sweep, and the opponent's bytes. Every number there is printed
with the corpus, the seed, the window and the rate it was measured at, and a number without its line is
not a result.

The block below is the record at `553187e7228b7c38d753f98f81198ebf66d2dcd8` and not a number on the
tree that is here now; it is kept because the record keeps what it printed.

    easy set: GAP-END|297 problems with a floor|97 have a gap|mean gap 0.3300|largest gap 2
              CURVE-PRICE 3.2400 -> 3.3200 lower false | LEARN|the drop is learning false
    hard set: GAP-END|298 problems with a floor|197 have a gap|mean gap 1.4329|largest gap 4
              CURVE-PRICE 5.4200 -> 5.1800 lower true  | LEARN|the drop is learning true

**`CURVE-PRICE` there is bits a cell, and a cell is a byte's top six bits** (`cells = byte >> 2`, `src/bin/net.rs`).
The `GAP-END` figures are steps and a count of problems. The block is a record and its numbers stay as the commit printed
them. What a byte costs is not these plus a constant: the two bits the cell drops are thrown away on the way in and put
back as `01` on the way out, and `CONTRIBUTING.md` carries that arithmetic.

## The one rule a merge keeps

**Nothing merges before `build, suite, clippy` and `the identity the commits carry` are `success` on the same sha that
is being merged.** Not `in_progress`, not "it will probably pass", not "I built it locally": `success` on that sha. The
branch protection on `main` requires both checks and refuses a merge while either is running, and the rule is written
here because a rule that is not written is a rule that gets remembered differently every time.

## Build and test

```
cargo build
cargo test
```

The crate has no dependencies: `Cargo.lock` names `labeed` and nothing else. The three checks a
change has to keep true are `cargo build --all-targets --locked`, `cargo test --locked` and
`cargo clippy --all-targets --locked -- -D warnings`, and `.github/workflows/verify.yml` runs them
on every pull request and on main.

`flip` reads its text from `CORPUS` and falls back to `corpus/train.txt` when the key is not set
(`src/bin/flip.rs`); a file that is not there is a run with no text and not a run on a default. The one
text in this repository is `tests/line/text.txt`, which is a fixture and not a corpus, and the suite
spawns `net` on it.
