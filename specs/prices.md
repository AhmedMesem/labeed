# Every price in the tree, and what each one leaves out

`J` is the judge, and `J` is only as honest as the prices it adds up. A move that predicts something and pays nothing
for it is not a cheap move: it is a move the price cannot see, and a verdict built on it is a verdict about the
accounting. This file walks the tree's moves - a rule, a split, a shape, a class, a law, a parameter - and states for
each one what it claims, what it pays, and the difference.

**The test every row is put to: is this quantity derivable from something already charged?** If it is, it costs zero
and charging it is a double count; if it is not, it costs bits and charging nothing is a free move. Both mistakes are in
this file: the class key charges its assignment twice (a set and the program that produced it), and the bits no rule
writes are charged nothing because the masks that name them are already paid for - and that second one is correct, which
is why it is a row marked "checked, not a defect" rather than a fix.

Every number below is from a run of the binary named beside it at that binary's defaults, on the commits this file
carries. A number without its line is not a price. `lattice`, `codes` and `dimension` compute bounds on a map and carry
no price, so they are not rows here.

## The table

| move | what it claims | what it pays | difference | where |
| --- | --- | --- | --- | --- |
| `mcts`: a bit's read set (n=12) | which sources a bit reads, and their signs | `log2 C(n,k) + k` a bit: `10.78` for the three-read bit the search keeps | was `n²·log2 3 = 19` a bit, `371` bits of law against the `272` the read set costs - **`99` bits overcharged, `26%` of the law's price**; fixed in this change, and the law the search finds is unchanged | `mcts` `LAW bits 272`, `J 1763` |
| `mcts`: the tree itself | 45 nodes, 12 decisions deep | nothing | the search is charged in `classkey` and in no other binary | `mcts` `GRAPH nodes 45` |
| `classkey`: the split (n=12) | a class key that grew to `C = 2` | `C·2^w + n·log2 C = 28` plus `search 2.00` | **the assignment is charged twice**: the set (`n·log2 C = 12`) and the program that produced it (`log2(classes·index_bits) = 2`). The honest total is `18`, not `30` | `classkey` `CLASSKEY classes 2 ... total 30.00`, `J 1873` |
| `classkey`: the per-position table | one table a position | `n·2^w = 96`, assignment free ("the position is its own index") | 0 - and this is the price `shapes` now uses too | `classkey` `POSITION law bits 96` |
| `shapes`: the per-position table (n=16, w=4) | the same object | entries `16·16 = 256`, assignment `0`, width `log2(n) = 4`, program `2048` = `2312` | charged `n·log2(n) = 64` for an assignment that is the position itself; fixed in this change | `shapes` `NODE ... per-position table w4 L 2312` |
| `shapes`: the shape that wins | one shape chosen out of the 17 that competed | `log2(17) = 4.09` bits | was `0`; fixed in this change | `shapes` `SELECTION moves 17` |
| `shapes`: the table shapes' program | the routine that fits them | `2048` bits, `2432` for softmax | charged - and this is the row that `kepler` contradicts | `shapes` `PROGRAM_BITS` |
| `mixed`: the bits no rule writes | "these bits keep their value" | `0` bits, and it is right | **checked, not a defect**: the write masks are already charged and the set of bits never written is read off them, so a charge for it would be the same information twice. The identity is the model class's default - the empty law costs `0` and pays through the data term when a bit does move | `mixed` `NORULE bits without a rule 8` |
| `mixed`: the growth's search | 18,350 candidate rules evaluated | nothing | free here, charged in `classkey` | `mixed` `SEARCH ... rules tried 18350` |
| `run`: the split mask | which `h` of the `n` bits are the low half | `log2 C(8,4) - 1 = 5.13` bits | was `0`; fixed in this change | `run` `SEARCH ... law bits 133` |
| `rules`: the window width | the width the law reads at | `log2(w+1) = 2` | the run tried 4 widths, `log2 4 = 2`: right by coincidence, the code is a self-delimiting code for `w` and not the selection cost | `rules` `LAW window 3 ... bits 30` |
| `kepler`: the exponent | `k = 1.497808` | `8` bits, and the law predicted with the `f64` | **the price says a grid of 256 values and the code uses a real**: the verdict is decided by this alone, see the section below | `kepler` `LAW ... k bits 8` |
| `kepler`: the method that found it | the fitting routine, `5,376` bits; the binary, `17,632` | nothing: printed beside the verdict and excluded from `L(rule)` | **the verdict is decided by this**: `23` bits of law against the table's `80` is a win of `57`; `23 + 5,376` against `80` is a loss of `5,319` | `kepler` `VERDICT law 23 bits|table 80 bits` |
| `laws`: the same four domains | exponent, constant, residuals | `8 + 10 + residual` bits per domain | same two rows as `kepler`, four times | `laws` `DOMAIN ... L(rule) 54` |
| `attention`: the trained parameters | `10n` integers in `{-2..2}` | `log2 5` each, `279` bits at n=12 | the weights are charged; the bucket structure that reads them is a family choice and is not | `attention` `ATTENTION ... weight bits 279` |
| `learn`: the oracle's weights | the planted window's reads given for free | `weight bits 101` | the oracle is the floor, and it is labelled as one | `learn` `ORACLE weight bits 101` |
| `planet`: the per-band law `M2` | amplitude, lag and level for every band: `3 × 18 = 54` | `54` - the price is the model's own count | 0, decided: the score stays on all 18 bands | the planet run, `M2 16214.8` |
| `planet`: the class key `M3` | `2C + L = 22` parameters and the split | `22·6.67 + log2 C(18,6) = 146.7 + 14.18` | the split is charged the set's `14.18`; if the classes come from a threshold on a fitted lag, the program is cheaper than the set - the same question as `classkey`'s row, and not decided | the planet run, `M3 16193.3` |
| `planet`: the fourteen-band variant | the same two laws scored on the 14 non-polar bands | `V2 = 42`, `N = 8,064`, `V3 = 18`, split `11.55` | a row in the record, not the result: it needs its own `H2`, `H3` over the fourteen bands and this audit does not have them | - |

## The planet, which is where the audit started

The run at the design point: `M2 16214.8` against `M3 16193.3`, a margin of `21.5` bits for the class key, on all 18
bands, with `b = ½log₂(10,368) = 6.6699` and `54` parameters charged. The earlier `-5.1` came from charging `50`
parameters for a model that carries `54`: four polar lags left the price while their positions stayed in `N`. Four
parameters are `26.7` bits, which is the whole difference between the two verdicts.

**The rule this row states, in one line: the score and the price cover the same set.** Every position the model is
judged on, every parameter it carries for those positions. The fourteen-band accounting is written above as a row so
that a reader can see what the choice costs; it is not the result.

## The exponent's price decides the Kepler verdict

`k` is charged `8` bits and then used as a `f64`: a grid of 256 values is the object the price names and the real is
the object the run predicts with. Three prices for the same exponent, each run, on both measured sets:

| the exponent's price | planets: law | margin over the table | moons: law | margin over the table | worst error |
| --- | --- | --- | --- | --- | --- |
| `8` bits, and the law predicted **on that grid** | `23` | `+57` | `18` | `+22` | `1.00%` |
| `22` bits, six decimals over `[0,4]` | `37` | `+43` | `32` | `+8` | `0.50%` |
| `64` bits, a real | `79` | `+0.95` | `74` | `-34` | `0.50%` |

The first row is the one that costs nothing and it is the one that does not hold: on the grid the eight bits buy
(`k = 1.500000` over `[0,4]`), the planets' worst error is `1.00%`, and the CI's own step refuses any run at or above
`1.00%`. The second row keeps the accuracy and takes `14` bits of the planets' margin and `14` of the moons'. The third
row is what "a real number" costs, and it turns the moons' win of `22` bits into a loss of `34`, and leaves the planets
at `0.95` bits - a tie.

**So the Kepler row is not decided by the method alone.** Before any ruling about whether a method's `5,376` bits are
inside `J`, the exponent's own price moves the planets' margin from `57` to `1`. A verdict that turns on which of three
prices a single parameter gets is not a verdict about the law.

## The method against a count of worlds

A method's bits are paid once and the worlds it produces are paid per world. That makes "law against table" the wrong
comparison for a method: it is one law against one table, and the table wins; one method against `W` worlds, and the
method wins once `W` is large enough. The crossover, on the numbers the runs print:

    W* = method / (table - law) per world

| family | method | table | law | `W*` routine | `W*` whole binary |
| --- | --- | --- | --- | --- | --- |
| the planets | `5,376` / `17,632` | `80` | `23` | `5,376/57 = 94.3` | `17,632/57 = 309.3` |
| the moons | `5,376` / `17,632` | `40` | `18` | `5,376/22 = 244.4` | `17,632/22 = 801.5` |

So on the planets' own numbers the fitting routine pays for itself after `95` worlds of that shape, and the whole
binary after `310`. Below that, the table written by hand per world is the cheaper description; above it, the method
is. **That is the number the Kepler row turns on, and it is a statement about how many worlds are coming, not about
which side of one comparison a fixed cost lands on.**

## What this change fixes

1. **`run`: the split mask.** `Law::bits()` priced the two tables and nothing for which half is low. `log2 C(8,4) - 1
   = 5.13` bits (`-1` because a mask and its complement with the tables swapped are the same law, which is why the
   search keeps `mask & 1`). `J 1541 → 1546` on both sides; `margin`, `split recovered` and `above truth 0` unchanged.
2. **`shapes`: the shape that wins.** It was chosen out of the 17 moves that competed and paid nothing for being the
   one chosen. `log2(17) = 4.09` bits, charged to every move alike so the order the CI checks does not move.
3. **`mcts`: the read set is a set.** `Law::bits()` charged `n²·log2 3` for every weight whether a bit read three
   sources or none - `19` bits a bit at `n = 12` against `10.78` for the three-read bit the search actually keeps. The
   law now costs `272` bits instead of `371`, `J 1861 → 1763`, and **the law the search finds does not change**: same
   reads, same `110` wrong transitions, same `40` nodes before the best. The lower bound uses the same price, so it
   falls from `232` to `4` - a weaker floor, still a floor. The two numbers the CI holds (`J mcts` at twelve and
   sixteen bits) are updated with it.
4. **`shapes`: the per-position assignment.** The table a position reads is the position itself, so naming it costs
   nothing - `classkey` says exactly that in its `POSITION` line and this binary charged `n·log2(n) = 64` bits for it.
   One object, one price: `L 2376 → 2312` on the per-position tables, and the order the CI checks does not move
   (parity still picks the per-position table, single still picks the shared one).

## Measured, not changed: the class-key refusal is the overcharge

`classkey` charges the class assignment twice - the set (`n·log2 C`) and the program that produced it
(`log2(classes·index_bits)`, printed as `search`). One of the two describes it; the cheaper one is the honest price,
and the program is cheaper: `2` bits against `12` at `C = 2, n = 12`.

Charging it once, on seeds `1..30`:

| | `single` world | `alternating` world |
| --- | --- | --- |
| the price as it stands | `C = 1` on all 30 | `C = 2` on 28, `C = 1` on `SEED=22` and `SEED=30` |
| the assignment charged once | `C = 1` on all 30 | `C = 2` on 29, `C = 3` on `SEED=8` |

At `SEED=22` the shared table costs `1526` and the split costs `1522`: **the split is `4` bits cheaper and the price
refused it because the same structure was charged `14` bits instead of `2`.** The falsification the CI checks -
`SEED=22` staying at `C = 1` - is therefore a result of the overcharge, not of the world. The single-law world stays
at `C = 1` on every seed either way, so the price is not letting structure in for free; it is refusing structure that
pays.

This is not changed here, because it moves a falsification result and not a price, and a falsification result is
decided with the user's eyes on it. The change is one line: drop the `n·log2(C)` term from `description()` and let the
`search` term carry the assignment.

## What stays open

- **`kepler`'s method is outside `L(rule)`** and `shapes`' method is inside it. One of the two is wrong and the choice
  is a decision about what `J` prices - the law, or the way it was found. The crossover above is the number that
  decides it.
- **The exponent's range is unstated** in `kepler` and `laws`: 8 bits is a price without a grid, and the printed
  precision is 13.5 bits above it. The section above prices the three readings; none of them is chosen here. `c`'s
  `10` bits have the same defect and a worse one: the grid they imply is the `T` range (`88` to `59,800` days) and `c`
  is a coefficient of order `0.2`, so the stated grid is not the object's range at all.
- **The search is charged in `classkey` and in no other binary.** `mixed` evaluates 18,350 rules and `mcts` 45 nodes
  for nothing.
- **The window width** costs `0` in `classkey` and `log2(w+1)` in `rules`.
