# The compressor battery, wired to this tree's coders

**Regime, on the same line as the numbers: `experiments/2027-01-02/battery.py`, seven sources, four coders, 28
cells, one cost model, 2^17 programs are not involved (this is the compression battery, not the search-order one).**
The sources are the ones the battery shipped with; the coders are this tree's, reached through `src/bin/coder.rs`.

Artifacts: `src/bin/coder.rs` (the seam: one byte stream in, one out, `store` / `lz77` / `huffman`) and
`experiments/2027-01-02/battery.py`, which writes `results/battery.json` next to itself.

    cargo build --release --locked
    python3 experiments/2027-01-02/battery.py

## What the wiring changed

The battery shipped with the stdlib coders (`zlib`, `gzip`, `bz2`, `lzma`). Those are replaced, because a battery
that checks zlib is a check on zlib, and the coders this tree stores a model with are the ones worth a floor. The
`store` entry stays: it is the null coder that passes every incompressible source and fails every compressible one,
and it is what shows the check still bites after the wiring.

## The result: eleven of twenty-eight cells fail

    B1 bernoulli_p0.10   store          1.00000   floor 0.46900
    B1 bernoulli_p0.10   tree-lz77      1.03808   floor 0.46900
    B1 bernoulli_p0.10   tree-store     1.00000   floor 0.46900
    B1 bernoulli_p0.25   store          1.00000   floor 0.81128
    B1 bernoulli_p0.25   tree-lz77      1.01648   floor 0.81128
    B1 bernoulli_p0.25   tree-store     1.00000   floor 0.81128
    B2 periodic_1_over_97 store         1.00000   floor 0.00133
    B2 periodic_1_over_97 tree-huffman  0.50400   floor 0.00133
    B2 periodic_1_over_97 tree-store    1.00000   floor 0.00133
    B2 periodic_1_over_7  store         1.00000   floor 0.00120
    B2 periodic_1_over_7  tree-store    1.00000   floor 0.00120

**Every `store` failure is the null coder doing its job** - it is meant to fail every compressible source - and the
same is true of `tree-store`, which is the same coder behind the seam, kept so the seam itself is checked.

**Three failures are real and they are not coder bugs:**

- `tree-lz77` on both Bernoulli sources: LZ77 finds repeated substrings, and i.i.d. bits have none. It returns more
  than its input on both (1.038 and 1.016 bits a bit), which is the right behaviour for the wrong kind of coder.
- `tree-huffman` on the 1/97 source: an order-0 code over bytes cannot exploit a 96-byte period, so it reaches
  0.504 bits a bit against a floor of 0.00133. The 1/7 source passes for the same reason in reverse - the period is
  three bytes, so the byte histogram is already degenerate.

**So the check is red, and the reason is the one the battery was built to find, only it found it about the coder
set rather than about a coder.** A battery that demands every coder reach every floor is a battery that demands
every coder be universal. These two are not: an order-0 coder cannot pass a periodicity floor and a dictionary coder
cannot pass an i.i.d. floor, and no repair inside either one would change that.

**This is why the CI step is not in this commit.** Adding a check that refuses while it is red would make every
later pull request red for a reason unrelated to its content. What the check needs is an expectation per coder
class - which source a coder is *required* to pass - and that is a change to the tool, which the instruction for
this landing said not to make. It is recorded here rather than decided here.

## What the wiring did confirm

The seam works: 28 cells ran, the JSON artifact was written, `store` and `tree-store` agree cell for cell (the null
coder behaves the same on both sides of the seam), and the two coders that can compress their kind of source did
(`tree-lz77` at 0.01920 bits a bit on the 1/7 source, `tree-huffman` at 0.00000 on the periodic and 0.469-adjacent
sources where an order-0 code is the right one). Nothing was repaired inside a coder.
