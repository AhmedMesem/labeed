# labeed

One law and one model, priced in bits. `J = N·H + 8·V + log2(M)` decides what a model is worth, and every
part of this tree is one claim measured against it: a latent chain (`src/latent.rs`), a transformer that
reads a window (`src/transformer.rs`) with a cache, a pyramid that reads a window at fewer positions
(`src/pyramid.rs`), a table of the facts the weights do not hold (`src/facts.rs`), the code length of a
store (`src/code.rs`), the whole store in one file (`src/store.rs`), and a rank-`r` adapter that grows the
store only where the law says it pays (`src/adapter.rs`). `src/step.rs` turns one declaration into the code,
the price line and the test that has to agree with it.

The laws are in `LAWS.md`. The rule every commit keeps is in `CONTRIBUTING.md`. Where the crate came from is
in `NOTICE`.

## Build

    cargo build --release --locked
    cargo test --locked
    cargo clippy --all-targets --locked -- -D warnings

The crate has no dependencies: `Cargo.lock` names `labeed` and nothing else. `.github/workflows/verify.yml`
runs the three on every pull request and on main, and refuses a suite that ran no tests.

## Run

Every line a binary prints carries `measured` or `computed`, and a number is a result only with the line that
printed it. The text is the owner's file and is not in this repository; `TEXT` and `EVAL` name it, and a path
that is not there is a run with no text and not a run on a default.

    # the map on a text: its orbit, its declarations, and J
    TEXT=corpus/train.txt EVAL=corpus/held.txt ./target/release/latent

    # three models on one held-out text: the map, the bigram, and a transformer checkpoint
    TEXT=corpus/train.txt EVAL=corpus/held.txt LOAD=corpus/ckpt.txt ./target/release/compare

    # walk a transformer; LOAD continues a walk and SAVE writes one
    TEXT=corpus/train.txt EVAL=corpus/held.txt STEPS=450 TOTAL=3000 D=64 LAYERS=2 HEADS=4 FF=256 CTX=64 \
      BATCH=8 RATE=0.0006 WARMUP=200 SAVE=corpus/ckpt.txt ./target/release/transformer

    # a pyramid: a window read at fewer positions, and the decoder that reads it back
    TEXT=corpus/train.txt EVAL=corpus/held.txt STEPS=1200 TOTAL=2000 SHRINK=4 LEVELS=3 SKIP=0 ROUTE=1 \
      ./target/release/pyramid

    # the predictor: the next byte from a pyramid's latents, or from the raw window
    TEXT=corpus/train.txt EVAL=corpus/held.txt CTX=64 ./target/release/predict

    # a token's cost with the cache and without it
    D=64 LAYERS=2 HEADS=4 FF=256 CTX=64 ./target/release/cachetime

    # the fact table under the bigram, and under the transformer's own margin
    STREAM=100000 K=4 SURE=0.25 ./target/release/facts
    LOAD=corpus/ckpt.txt STREAM=100000 SURE=0.9 ./target/release/tfacts

    # what each store costs to write down, and J both ways
    LOAD=corpus/ckpt.txt ./target/release/codelen

    # the whole store in one file, and the same J on both sides of it
    LOAD=corpus/ckpt.txt SAVE=corpus/memory.bin ./target/release/memory

    # the online objective: the store written as the text streams, every byte priced
    TEXT=corpus/train.txt ./target/release/online

    # forgetting: what a new task costs the old one, in bits
    TEXT=corpus/train.txt ./target/release/forget
    TEXT=corpus/train.txt RANDOM_B=7 ./target/release/forget

    # a rank-r adapter: does a growth on a second text earn its bytes?
    OLD_TEXT=corpus/train.txt OLD_HELD=corpus/held.txt NEW_TEXT=corpus/other.txt NEW_HELD=corpus/other-held.txt \
      RANK=4 ./target/release/grow

One measured run, from `compare` on Pride and Prejudice (Gutenberg #1342, sha256 `db9ada26…`), trained on the
first 600,000 bytes and held out on the next 100,000:

    EVAL|text corpus/held.txt|held out yes|bytes 100000|positions 799744|H trained 0.381986|H after 0.381864
    BASE|bigram|H 0.427324|positions 799992|table 65536 bytes|not priced
    MAP|d 16|V 289 bytes|H 0.859933|N 199984
    PRICE|H 0.381864|N 799744|8V 966400.0000|log2M 8.0000|J 1271801.2709 bits|J per position 1.590260
    THRESHOLD|dV 120511 bytes|dH 0.477116 bits a bit|N pays 2020657|positions|N pays in text 252582 bytes

## The one rule a merge keeps

Nothing merges before `build, suite, clippy` and `the identity the commits carry` are `success` on the same
sha that is being merged. `CONTRIBUTING.md` has the rest.
