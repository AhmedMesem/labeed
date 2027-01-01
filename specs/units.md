# The units the run prints

The letters on a run's lines are units, and three of them have carried more than one meaning in this
project's own writing. This file is the one place that says what each letter is **as the binary prints
it**, with a real run quoted whole.

A number is published with the line that produced it. A number without its line is a number whose
units nobody can check.

## The reference run, quoted whole

```
KEYS=0 HALLUC=0 GROUND_D=20 CORPUS=corpus/book_train.txt TRAIN_CHARS=1137205 \
ALPHABET_FILE=corpus/alphabet_book.txt EVAL=corpus/book_eval_clean.txt EVAL_CHARS=1176000 \
D=20 FF=20 MAXLEN=12 MIX=0 ORDERS=4 SPACEWORD=1 STEPS=0 LOAD=ckpt/R12.bin SAY=0 ESCAPE=2 \
QUANT=0 PRICE_WORDS=2000 CONV=3 LAMBDA=0.9 SPAN=12
```

```
LOSS|H 2.7938|N 1175999|k 6780|k active 6380|cells 54240 bits naive|packed 0 bytes values 0 bytes scales|loose 6780 cells 54240 bits|8k 54240|8k active 51040|L 3719375.0 bits|L active 3693775.0 bits|L packed 3285455.0 bits|L per position 3.162737|L active per position 3.140968|mode SPACEWORD=1 ESCAPE=2 K 1|LAMORDERS unset (5 ones)|commit unset|measured
J|H 2.7938|N 1175999|alphabet 28|k 6780|log2N 20.1655|V 54240 bytes|V bits 433920|V packed 0 bytes|8V 433920.0 bits|J 3719375.0 bits|J per position 3.162737|J bic 3353815.9 bits|J bic per position 2.851887|J bic capacity 68360.9 bits|J bic delta -365559.1 bits|L 3719375.0 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+8V|J bic formula H*N+(k/2)*log2N|measured
```

## The letters

| letter | what it is | unit | where it comes from |
| --- | --- | --- | --- |
| `N` | the positions the price was taken over | position | the eval text, one position a symbol; `EVAL_CHARS=1176000` gives `N 1175999` because the first symbol has no context before it and is not priced |
| `H` | the mean cost of predicting one position | bit / position | the mean over the `N` positions, printed to four decimals, eight with `PRECISE=1`. **The four-decimal `H` is rounded: `J` and `L` are computed from the unrounded mean.** |
| `k` | the live cells of the store | cell | `k active` is the cells a position reads |
| `V` | the whole store | byte | `store_bits_full().div_ceil(8)`; `V bits` is the same store in bits, `8V` is that term |
| `J` | `H·N + 8V` | bit | the definition: the store is priced at its bytes, 8 bits each. `J per position` is `J/N` |
| `J bic` | `H·N + (k/2)·log2(N)` | bit | the capacity estimate of the same model term, printed beside `J` for comparison and never added to it. `J bic per position` is `J bic/N` |
| `J bic capacity` | `(k/2)·log2(N)` | bit | that term on its own: what it takes to describe `k` free parameters at the resolution `N` positions can distinguish |
| `J bic delta` | `J bic - J` | bit | which of the two readings is the larger, in one number |
| `L` | `H·N + 8V` | bit | the description length; `L packed` uses the packed store instead of the whole one, so the quantizer's saving stays visible |
| `log2N` | `log2(N)` | bit | the resolution the capacity is measured at |
| `lambda`, `log2lambda`, `positions` | the longest cycle of the state's map | states, bit, position | `positions = log2lambda / H`. A **diagnostic**: it moves against quality, so it never enters `J`. Printed only when `CYCLE=1` |

Two things a reader should not have to rediscover:

- **`J` is not `H·N + (k/2)·log2(N)`.** `J` takes the store's bytes; the capacity estimate is printed
  beside it as `J bic`. Adding the two would charge the model twice, which is why they are printed side by
  side.
- **`H` on the line is rounded.** `2.7938 × 1175999 = 3285506.0`, and `J - 8V = 3285455.0`, so the mean
  the arithmetic used is `2.793756…`. Any check of `J` from the printed `H` will be out by the rounding,
  about 51 bits on this run, and that is the rounding and not a fault.

## Two definitions of `J`, and the name of the third number

**The definition is `J = H·N + 8V`.** That is what the `J` line prints and what a change is judged on: the
store is a file, a file is counted in bytes, and a byte is 8 bits.

`H·N + (k/2)·log2(N)` is the other estimate of the same model term, and the run prints it beside `J` as
`J bic`. It is a different number: on the reference, `J bic` is 3,353,815.9 bits and `J` is 3,719,375.0.

**`L_xz` is a third quantity with its own name, and it is not on the `J` formula.** It is the checkpoint file on disk
compressed with `xz -9`, times eight: `ckpt/C20.bin` is 54,904 bytes, it compresses to 52,208 bytes, so `L_xz = 417,664`
bits. **No binary in this tree prints it**, `xz` is not in the tree, and no check guards it: it is a hand-run measurement
of a file, and it is quoted only where the file itself is the subject. It is never a column beside `J`, because the two
are on different quantities - `J` prices the store the run counts, and `L_xz` prices a file on disk.

**The reference is one model: the run line above.** Its numbers are `k = 6,780`, `V = 54,240` bytes, `H = 2.7938`,
`J = 3,719,375.0` bits, and every one of them is printed by the run that line names. The table below is **not** the
reference: its rows are three arms, each its own model, and the store column is derived from each row's own `J` and `H` at
`N = 1,175,999` (`V = (J - H·N)/8`), because no run line for those arms is quoted here.

| arm | `k` | `H` | `J` | `V`, derived |
| --- | --- | --- | --- | --- |
| the tables arm | 6,860 | 2.7031 | 3,248,010.4 | 8,645.9 |
| the bits on the triangle arm | 6,060 | 3.5769 | 4,267,532.2 | 7,637.7 |
| the point encoding arm | 6,060 | 3.6038 | 4,299,166.5 | 7,637.7 |

Evaluated on `H` as printed, four decimals. The run uses the unrounded mean, which is why the tables arm's printed `J` is
3,248,040.8 and the row says 3,248,010.4: 30.4 bits of rounding, not a second definition.

**The arms' store is not the file's size, and the two are never quoted for each other.** The tables arm's derived store is
8,645.9 bytes; the checkpoint on disk is 54,904 bytes and its compressed form is 52,208. Nothing in this tree explains the
difference - the run's `V` is the store it counts and the file is what the file weighs - so a reader gets both, each with
the name of the thing it measures, and no arithmetic that mixes them.

## The law this `J` is read by

`specs/state-law.md` is **the state law**: `ΔJ = N·ΔH + 8·ΔV`, the price of one byte `8/N` bits a position,
and the condition under which a change pays for its bytes. It is not the destiny law, which is about the
cycles and tails of a deterministic map and is a different object.

## The reserved corpus

`corpus/book_eval_clean.txt` (1,176,000 bytes, sha256
`9ee54ae97d2e3ae1e6c876dbce680139165097665e3e88106eb8c58e848f76c8`) is the held-out. **No run trains on
it.** It is the text `EVAL` names when a number is published, and the reference line above is the run
every arm is compared against.

`corpus/book_train.txt` is the training text. `corpus/alphabet_book.txt` is the declared alphabet, one
`U+XXXX` a line in order of first appearance, and it is read as declared rather than rebuilt from the
corpus: a different alphabet on the same weights gives a different number.

**One declaration for every slice of the corpus.** The alphabet is written from the **largest** text and passed to every
slice: a slice carries fewer symbols than the whole, so an alphabet generated per slice would make the small end of a curve
a model with a different input. A symbol a slice does not carry is a row with a zero count, which is the right number and
not a missing one.

**The counts are not quoted here.** `ledger alphabet` wrote the declaration and it left the tree in #458, so nothing now
prints how many distinct characters a text has or how many survive the typographic fold; the alphabet file is the
declaration and its size is whatever the file holds. A count that no binary prints is a number without a ground, and it is
not written down.

## What is not here

There is no script in this tree that runs the reference path and an arm and produces `H`, the compressed
checkpoint and `J` in one command. Every run is assembled from the environment, and this file plus the
log entry is what records it. A published number without its line is not reproducible and should not be
quoted.
