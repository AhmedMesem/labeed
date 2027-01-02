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

    # the model that would actually run: H before and after the store, and the J of each
    LOAD=corpus/ckpt.txt ./target/release/readpath

    # what the parts that cost no bits are carrying: five ablations, the linearity radius, the preimage test
    LOAD=corpus/ckpt.txt ./target/release/nonlinear
    LOAD=corpus/ckpt.txt ./target/release/linearity
    LOAD=corpus/ckpt.txt ./target/release/gain
    # the compressor battery: every coder against a provable floor, not against another coder
    cargo build --release --locked && python3 experiments/2027-01-02/battery.py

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

    BASE|bigram|order 1|H 0.427324|N 799992|table 65536 bytes|not priced|measured
    MAP|d 16|depth 18|bytes 120000|epochs 40|cap 2048|rate 0.1|stride 469|V 289 bytes|H 0.930568|N 799984|bits a bit|measured
    TRANSFORMER|d 64|layers 2|heads 4|ff 256|ctx 64|step 1350|V 79795 bytes|H 0.381986|N 799744|bits a bit|measured
    PRICE|model map|H 0.930568|N 799984|8V 2312.0000|log2M 4.2479|J 746756.1568 bits|J per position 0.933464|computed
    PRICE|model transformer|H 0.381986|N 799744|8V 638360.0000|log2M 8.0000|J 943859.2012 bits|J per position 1.180202|computed
    THRESHOLD|dV 79506 bytes|dH 0.548582 bits a bit|N pays 1159440|positions|N pays in text 144930 bytes|computed

The crossover is where the transformer's better `H` pays for its bytes, and it is one corpus-size step away
rather than out of reach: at a million positions the map is still cheaper, and the crossover sits 16% above that
length. On the byte-a-weight store it sat 102% above it, so the companded six-bit store moved the crossover
close to a text this size. Both `codelen` and `compare` price the whole held file, so their `N` and `H` are the
same numbers and a line from one can be checked against a line from the other.

Two measurements about the store that a reader would otherwise guess at, and guess wrong.

**A weight count is not a stored cost.** The position table is `ctx·d = 4096` weights of the 120576, which at six
bits a weight would be 32768 bits. Written down, on a model trained for 400 steps at the published shape, it is
**2798 packed bytes, 22384 bits** - measured by writing the same trained model twice, once with its table and once
without, and subtracting. A barely trained model's table costs 108 bytes, because it has almost no entropy yet;
the number moves with training, which is why it is measured rather than counted.

**A vector speed-up is not the model getting faster.** `src/bin/simdbench` measures an `int8` by `int8` dot
product at 2.8x on a row of 64 and 6.1x on the whole store, and the two paths return the same integer. Nothing in
the model calls it: the model's arithmetic is `f64`, so the 6.1x is what a quantised read would buy, not what the
tree spends today.

## The one rule a merge keeps

Nothing merges before `build, suite, clippy` and `the identity the commits carry` are `success` on the same
sha that is being merged. `CONTRIBUTING.md` has the rest.
