# labeed

A model in the integers: two levels, the characters inside a word and the words between each other,
and a count table mixed into its logits.

**The tree carries no code on 1 January.** Every file under `src/` left in the commit that carries
this paragraph, and `src/lib.rs` is empty so the crate still builds and the two required checks still
report. What the model was, and every number it printed, is in the history at
`b343ed2f36b850a228f44c96eaf8cf5a8689d6f3`. The crate is the model work that used to live in
`sigha-app/Sigha` as `crates/labeed`, moved out with its history; the commits are the ones that
touched that path, not a fresh copy.

There is no build-time width: `LABEED_D` is gone and no width is fixed when the crate is built.
`build.rs` is still here, and it does not set a width: it reads `git rev-parse HEAD`, whether the tree
was dirty, and the build time, and hands them to the crate as `LABEED_HEAD`, `LABEED_DIRTY` and
`LABEED_BUILT`, so a binary can say which tree it was built from instead of which tree it is sitting
in. With `src/` empty nothing reads the three yet; the script stays because it is the build's identity
and not the model's.

The model's persistent state is a file the run names with `SAVE` and reads back with `LOAD`; the
tree carries none.

## The objective

Every change is judged by one number:

    J = price + 8·V + log2(M)

`price` is the answer's own cost: the steps of the chain plus the number of variables it touched. `V`
is the model's size in bytes - one byte for every weight and every bias - and `8·V` is what those
bytes cost in bits. `M` is the actions the search tried, so `log2(M)` is what it cost to name the one
it picked out of the ones it looked at.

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

## What the two sets print

The run works through a set of problems and prints, for each one, the cheapest chain that exists and the chain the
search reached:

    cargo run --release --bin net                        # the easy set
    SET=300 TRIES=200 HARD=1 cargo run --release --bin net   # the hard set

Measured on `553187e7228b7c38d753f98f81198ebf66d2dcd8`:

    easy set: GAP-END|297 problems with a floor|97 have a gap|mean gap 0.3300|largest gap 2
              CURVE-PRICE 3.2400 -> 3.3200 lower false | LEARN|the drop is learning false
    hard set: GAP-END|298 problems with a floor|197 have a gap|mean gap 1.4329|largest gap 4
              CURVE-PRICE 5.4200 -> 5.1800 lower true  | LEARN|the drop is learning true

So the easy set is not a set with no gap: a third of it has one, worth a third of a step on average, and the answers'
price does not fall over it. The hard set has a gap on two thirds of it and the price does fall there. The gap is what
says whether a set can measure a model at all.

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

The run requires its text and defaults none: `flip` reads `CORPUS`, prints its lines and exits 2 if it is
missing. A text is not in this repository and not on a runner, so no step in `verify.yml` runs them.
