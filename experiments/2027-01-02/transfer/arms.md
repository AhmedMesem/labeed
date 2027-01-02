# Four stored objects over one examined archive, priced in bits

`arms.py` (MEASURED, deterministic; `python3 arms.py` writes `results/arms.json`). It reuses this
archive's own harness: the 1-bit-state program space of `grammar.py` (131,072 programs), the
12-domain sequence of `loop.py` with its held-out tail (domains 9-12 are never used to build a
store), and the rule that a domain is solved when the first exact program is reached.

**A search here is a total order over the space.** `m` is the position at which the first exact
program is reached, so the search costs `log2(m)` bits and the answer costs its own ANF
description. Every arm is an order plus the description of what it stores:

    J(arm) = sum_domains ( program_bits + log2(m) ) + store_bits(arm)

`H` is not a column: every program any arm reaches is exact on the domain's 64,000 held-out bits,
so `N*H = 0` for all of them and the arms differ only in search bits, program bits and store bits.
That is a property of this space, not of the arms.

## The four arms

| # | arm | stored object | priced at |
|---|---|---|---|
| 1 | penalty features (GLS) | feature -> penalty table, feature = the ANF mask of `g` (8 bits) | 12 bits an entry, non-zero entries only |
| 2 | injected patterns (PILS) | the `(g, s0)` pairs that recur among the elites | 12 bits a pattern (8 + 1 + 3 for support) |
| 3 | delta of two elites | which components differ between the last two elites | 17 + 2 + 9 bits |
| 4 | cheap classifier | a threshold on a 100-bit probe of the domain's training data, refit after each domain | 6 bits |

Arm 1 demotes the shapes common among the programs examined and rejected. Arm 2 puts programs whose
`(g, s0)` recurs among the elites at the front of the order. Arm 3 promotes programs that match an
elite on the components the last two elites agree on, because the component they differ in is not
what makes them exact. Arm 4 orders by whether the program gets at least `threshold` of the first
100 training positions right, which is a cheap feature and not the full 4,000-position score.

## The result, 12 domains

| arm | search | store | program | J | saving in-sequence | saving on the tail |
|---|---|---|---|---|---|---|
| fixed (baseline) | 123.9 | 0 | 342.0 | 465.9 | 0.0 | 0.0 |
| 1 penalty | 123.9 | 3,072 | 342.0 | 3,537.9 | 0.0 | 0.0 |
| 2 patterns | 104.3 | 12 | 351.0 | 467.3 | +9.9 | +9.7 |
| 3 delta | 113.4 | 37 | 330.0 | 480.4 | +16.4 | -5.9 |
| 4 classifier | 78.6 | 6 | 342.0 | 426.6 | +36.6 | +8.6 |

Bits, over the whole sequence. "Saving" is `sum(log2(m_fixed) - log2(m_arm))` against the
from-scratch control, which is the same search with no store.

Three readings, all of them the harness's:

- **The penalty table carries no information here.** Every one of the 256 output shapes is rejected
  at least once in the first domain, so every program is demoted equally and the order is the
  baseline's, to the last candidate, on all 12 domains. 3,072 bits bought nothing.
- **Two arms buy search and one of them pays for it.** Patterns saves 19.6 bits of search but
  steers to a dearer exact program on `add10` (44 candidates instead of 22,228, and a costlier
  program), so `J` ends 1.4 bits above the baseline. The delta saves 10.5 bits of search and 12
  bits of program and still loses 14.5, because the rule costs 37 bits and its tail is worse than
  from scratch (-5.9).
- **The classifier is the only arm that pays**: 6 bits of store for 45.3 bits of search, `J` 39.3
  bits under the baseline, and 8.6 of those bits are on the tail it never learned on. Its failure
  is `sub8`/`sub9`, where the probe does not separate the exact programs (73,005 candidates, the
  same as from scratch).

## The composite

One examined archive (the elites plus the first `R` rejects of every domain already solved)
described once, the four rules over it as fixed procedures, and the four scores summed into one
order. `J(composite) = archive_bits + the four parameter sets + 4 weights (3 bits each) + search +
program`, and the archive's members are priced at their own ANF cost.

| composite | archive | rules | search | store | J |
|---|---|---|---|---|---|
| R = 8 rejects | 5,905 | 76 | 96.4 | 5,981 | 6,428.4 |
| R = 32 rejects | 13,001 | 76 | 96.4 | 13,077 | 13,524.4 |
| R = 64 rejects | 21,443 | 76 | 96.4 | 21,519 | 21,966.4 |

Against the sum of the four single arms (4,912.2) and the best single (426.6), the composite loses
by 1.3x at the smallest archive and by 51x at the largest, and its search (96.4) is worse than the
classifier alone (78.6): the four scores fight each other. The sharing is not real in this space.
The archive is described once, but it is a description no single arm needed, and at 12 domains its
cost is 12.9x the whole four-arm sum.

**What this result is a statement about.** The entire learning effect in this space lives inside
`log2(131,072) = 17` bits a domain, and the search term is 123.9 bits over the whole sequence
against 342 bits of program. Any store bigger than a few bits cannot pay. This is a measurement of
the 17-bit ceiling, not evidence against a composite built in a space with more headroom.
