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

    J = H·N + 8·V + log2(M)

H is bits a position, N the positions the price was taken over, V the store in bytes, and M the distinct states the search measured: the third term is what it costs to name the state the run picked out of the ones it looked at, and a search that leaves it out is quoting a model nobody had to find. H is the prediction cost, so lower H is more knowledge; the second term is the store at 8 bits a byte, which is the width of the file the model keeps and not a choice.

The units above are the units of the printed line and not of this paragraph: `H` is bits a position, `N` positions, `V` bytes, and `J` bits. The pages that spelled that out line by line left the tree on 1 January, and the numbers they carried left with them - what a run prints is what the run says.

A change earns its place only if J falls. A model that lowers H by growing k more than the bits it saves is a loss, and so is one that shrinks k and pays for it in H.

Every model is a bet on N. A store of 8·V bits has to save 8·V/N bits a position to pay for itself, so an idea that loses on a 24 KB document can win on a gigabyte one. Quote the break-even N with the number, not the number alone.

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

The run requires its text and defaults none: `flip` and `depth` read `CORPUS`, print their lines and exit 2 if it is
missing. A text is not in this repository and not on a runner, so no step in `verify.yml` runs them.
