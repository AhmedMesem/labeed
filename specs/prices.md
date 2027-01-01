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
| `classkey`: the split (n=12) | a class key that grew to `C = 2` | `C·2^w = 16` plus `search 2.00` for the program that says which class each position reads | the assignment was charged twice - the set (`n·log2 C = 12`) and the program (`2`) - and the program is the cheaper code: `total 30 → 18`, `J 1873 → 1861` | `classkey` `CLASSKEY|classes 2|description 16|search 2.00|total 18.00|J 1861` |
| `classkey`: the per-position table | one table a position | `n·2^w = 96`, assignment free ("the position is its own index") | 0 - and this is the price `shapes` now uses too | `classkey` `POSITION law bits 96` |
| `shapes`: the per-position table (n=16, w=4) | the same object | entries `16·16 = 256`, assignment `0`, width `log2(n) = 4`, program `2048` = `2312` | charged `n·log2(n) = 64` for an assignment that is the position itself; fixed in this change | `shapes` `NODE ... per-position table w4 L 2312` |
| `shapes`: the shape that wins | one shape chosen out of the 17 that competed | `log2(17) = 4.09` bits | was `0`; fixed in this change | `shapes` `SELECTION moves 17` |
| `shapes`: the table shapes' program | the routine that fits them | `2048` bits, `2432` for softmax | charged - and this is the row that `kepler` contradicts | `shapes` `PROGRAM_BITS` |
| `extract`: a factor's name | which of the family's factors it is: a power, a shift, a logarithm | `log2(7 + 8 + 1) = 4` bits, one code over the union | the three kinds were priced as three codes (`log2 7`, `log2 8`, `log2 2`), whose Kraft sum is `2.5`: not a prefix code, and the factor's kind was free. `1.32` bits short | `extract` `NAMES|name bits 4.00|kraft sum 1.000|one code true` |
| `run`: the split mask | which `h` of the `n` bits are the low half | `log2 C(8,4) - 1 = 5.13` bits | was `0`; fixed in this change | `run` `SEARCH ... law bits 133` |
| `rules`: the window width | the width the law reads at | `log2(widths tried)`: `2` at four widths | was `log2(w+1)`, a code for `w` and not the selection: equal at `w = 3` and a bit short at `w = 1`; the law at `MAXW=2` goes `42 → 41` bits | `rules` `WIDTH|widths tried 4|choice 2.00 bits` |
| `kepler`: the exponent | `k = 1.497808` | `log2(4 / 1e-6) = 21.93` bits on a declared grid `[0,4]` at a part in a million, and the law is predicted on it | was `8` bits with no grid at all while the law was predicted with the `f64` | `kepler` `EXPONENT|bits 21.93` |
| `kepler`: the constant | `c = 0.201792` | `log2((1 - 1e-3) / 1e-6) = 19.93` bits on `[0.001, 1]`, the range the coefficient lives on | was `10` bits on `log2(T range / t_step)`, the grid of a *period*: quantised onto it, `c = 0.2` lands at `-28.6` and the law predicts negative periods. **The moons' verdict flips with it**: `42` bits of law against the table's `40`, a loss of `2` | `kepler` `CONSTANT|bits 19.93`, `MOONS VERDICT|law 42 bits|table 40 bits|cheaper by -2` |
| `kepler`: the method that found it | the fitting routine, `5,376` bits; the binary, `17,632` | nothing: printed beside the verdict and excluded from `L(rule)` | **the verdict is decided by this**: `47` bits of law against the table's `80` is a win of `33`; `47 + 5,376` against `80` is a loss of `5,323` | `kepler` `VERDICT law 47 bits|table 80 bits` |
| `laws`: the same four domains | exponent, constant, residuals | `8 + 10 + residual` bits per domain | same two rows as `kepler`, four times | `laws` `DOMAIN ... L(rule) 54` |
| `attention`: the trained parameters | `10n` integers in `{-2..2}` | `log2 5` each, `279` bits at n=12 | the weights are charged; the bucket structure that reads them is a family choice and is not | `attention` `ATTENTION ... weight bits 279` |
| `planet`: the per-band law `M2` | amplitude, lag and level for every band: `3 × 18 = 54` | `54` - the price is the model's own count | 0, decided: the score stays on all 18 bands | the planet run, `M2 16214.8` |
| `planet`: the class key `M3` | `2C + L = 22` parameters and the split | `22·6.67 + log2 C(18,6) = 146.7 + 14.18` | the split is charged the set's `14.18`; if the classes come from a threshold on a fitted lag, the program is cheaper than the set - the same question as `classkey`'s row, and not decided | the planet run, `M3 16193.3` |
| `planet`: which model the run settles on | one of `M1`, `M2`, `M3` | `log2 3 = 1.58` bits, paid by the settled model | was `0`: the line read as "M3 is the model". The margin between `M2` and `M3` stays `21.5`, the price of the answer is `20.0` | `planet` `CHOICE|models 3|bits 1.58`, `CLAIM3|margin after choice 20.0` |
| `planet`: the fourteen-band variant | the same two laws scored on the 14 non-polar bands | `V2 = 42`, `N = 8,064`, `V3 = 18`, split `11.55` | a row in the record, not the result: it needs its own `H2`, `H3` over the fourteen bands and this audit does not have them | - |

## The planet, which is where the audit started

The run at the design point: `M2 16214.8` against `M3 16193.3`, a margin of `21.5` bits for the class key, on all 18
bands, with `b = ½log₂(10,368) = 6.6699` and `54` parameters charged. The earlier `-5.1` came from charging `50`
parameters for a model that carries `54`: four polar lags left the price while their positions stayed in `N`. Four
parameters are `26.7` bits, which is the whole difference between the two verdicts.

**The rule this row states, in one line: the score and the price cover the same set.** Every position the model is
judged on, every parameter it carries for those positions. The fourteen-band accounting is written above as a row so
that a reader can see what the choice costs; it is not the result.

## Two numbers, two grids, and the moons' verdict

The exponent and the constant were both charged as if their grids were the data's: the exponent `8` bits with no grid
named, the constant `10` bits on the grid a *period* lives on. Both are now written on grids of their own - `k` on
`[0,4]` at a part in a million, `c` on `[0.001, 1]` at a part in a million - and both laws are predicted on them.

| | law | table | verdict |
| --- | --- | --- | --- |
| the planets | `47` | `80` | the law wins by `33` |
| the moons | `42` | `40` | **the law loses by `2`** |

On four measured moons the law is dearer than writing the four periods down. That is the result the old price hid by
charging the constant a grid that was not its own: with `c` at `10` bits the moons' law read `32` and won by `8`.

## What the three exponent readings were

The exponent was charged `8` bits with no grid named, and the law was then predicted with the full-precision `f64`:
the price and the object were two different things. It is now written on a declared grid - `[0, 4]` at a part in a
million, `log2(4e6) = 21.93` bits - and predicted on it, which is the only reading in which the price and the object
agree. The planets' law goes `23 → 37` bits and the moons' `18 → 32`; the margins over the table go `57 → 43` and
`22 → 8`.

The other two readings were measured and are recorded here without their numbers, because they are not in the tree and a
number that no run prints is a number nobody can check: eight bits with the law predicted *on the eight-bit grid* keeps
the law at `23` bits but puts the planets' worst error at the CI's own `1.00%` gate, and sixty-four bits - a real - is a
tie on the planets and a loss on the moons. The measurements are in the commit that made this change.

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
4. **`classkey`: the assignment is charged once.** The set (`n·log2 C = 12`) and the program that produced it (`2`) are
   the same information, and the program is the cheaper code. `total 30 → 18`, `J 1873 → 1861`, and the split the data
   pays for at `SEED=22` is no longer refused by the twelve bits the price was adding twice.
5. **`shapes`: the per-position assignment.** The table a position reads is the position itself, so naming it costs
   nothing - `classkey` says exactly that in its `POSITION` line and this binary charged `n·log2(n) = 64` bits for it.
   One object, one price: `L 2376 → 2312` on the per-position tables, and the order the CI checks does not move
   (parity still picks the per-position table, single still picks the shared one).

## The class-key refusal was the overcharge, and it is gone

`classkey` charged the class assignment twice - the set (`n·log2 C`) and the program that produced it
(`log2(classes·index_bits)`, printed as `search`). One of the two describes it, and the program is the cheaper code: `2`
bits against `12` at `C = 2, n = 12`.

With the set's term gone, the run on `SEED=22` splits where it used to refuse: the shared table costs `1526` and the
split `1522`, four bits under it, and the refusal had been the twelve bits the price was adding for information it
already had. `SEED=30` splits for the same reason, `SEED=8` grows to `C = 3`, and the single-law world stays at `C = 1`
on every seed - so the price is not letting structure in for free, it was refusing structure that pays. The falsification
the CI checked (`SEED=22` staying at `C = 1`) was a result of the overcharge and not of the world, and any step that
asserts it has to flip with this change.

## What stays open

- **`kepler`'s method is outside `L(rule)`** and `shapes`' method is inside it. One of the two is wrong and the choice
  is a decision about what `J` prices - the law, or the way it was found. The crossover above is the number that
  decides it.
- **`laws`' exponent is still 8 bits with no grid**, the price `kepler` had before this change; `kepler`'s is now
  `log2(4e6)` on a declared grid. `c`'s `10` bits have the same defect in both and a worse one: the grid they imply is
  the `T` range (`88` to `59,800` days) and `c` is a coefficient of order `0.2`, so the stated grid is not the
  object's range at all.
- **The search is charged in `classkey` and in no other binary.** `mcts` evaluates 45 nodes for nothing.
- **The window width** costs `0` in `classkey` and `log2(w+1)` in `rules`.
