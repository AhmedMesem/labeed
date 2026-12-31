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
D=20 FF=20 MAXLEN=12 MIX=0 ORDERS=4 SPACEWORD=1 STEPS=0 LOAD=ckpt/C20.bin SAY=0 ESCAPE=2 \
QUANT=0 PRICE_WORDS=2000 CONV=3 LAMBDA=0.9
```

```
LOSS|H 2.7031|N 1175999|k 6860|k active 6460|cells 54880 bits naive|packed 0 bytes values 0 bytes scales|loose 6860 cells 54880 bits|8k 54880|8k active 51680|L 3233753.3 bits|L active 3230553.3 bits|L packed 3178873.3 bits|L per position 2.749793|L active per position 2.747071|mode SPACEWORD=1 ESCAPE=2 K 1|LAMORDERS unset (5 ones)|commit unset|measured
J|H 2.7031|N 1175999|alphabet 28|k 6860|log2N 20.1655|V 6860 bytes|V bits 54880|V packed 0 bytes|8V 54880.0 bits|cap 69167.5 bits|J 3248040.8 bits|J per position 2.761942|J store 3233753.3 bits|J store per position 2.749793|J delta 14287.5 bits|L 3233753.3 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+(k/2)*log2N|measured
```

## The letters

| letter | what it is | unit | where it comes from |
| --- | --- | --- | --- |
| `N` | the positions the price was taken over | position | the eval text, one position a symbol; `EVAL_CHARS=1176000` gives `N 1175999` because the first symbol has no context before it and is not priced |
| `H` | the mean cost of predicting one position | bit / position | the mean over the `N` positions, printed to four decimals, eight with `PRECISE=1`. **The four-decimal `H` is rounded: `J` and `L` are computed from the unrounded mean.** |
| `k` | the live cells of the store | cell | `k active` is the cells a position reads |
| `V` | the whole store | byte | `store_bits_full().div_ceil(8)`; `V bits` is the same store in bits, `8V` is that term |
| `cap` | `(k/2)·log2(N)` | bit | the capacity estimate of the model term: what it takes to describe `k` free parameters at the resolution `N` positions can distinguish |
| `J` | `H·N + cap` | bit | `J per position` is `J/N` |
| `J store` | `H·N + 8V` | bit | the other estimate of the same model term, printed beside `cap` and never added to it |
| `L` | `H·N + 8V` | bit | the description length; `L packed` uses the packed store instead of the whole one, so the quantizer's saving stays visible |
| `J delta` | `J - J store` | bit | which of the two estimates is the larger, in one number |
| `log2N` | `log2(N)` | bit | the resolution the capacity is measured at |
| `lambda`, `log2lambda`, `positions` | the longest cycle of the state's map | states, bit, position | `positions = log2lambda / H`. A **diagnostic**: it moves against quality, so it never enters `J`. Printed only when `CYCLE=1` |

Two things a reader should not have to rediscover:

- **`J` is not `H·N + 8V`.** `J` takes the capacity term; `H·N + 8V` is printed beside it as `J store`
  and as `L`. Adding the two would charge the model twice, which is why they are printed side by side.
- **`H` on the line is rounded.** `2.7031 × 1175999 = 3179318.2`, and `J - cap = 3178873.3`, so the mean
  the arithmetic used is `2.703111…`. Any check of `J` from the printed `H` will be out by the rounding,
  about 600 bits on this run, and that is the rounding and not a fault.

## Two definitions of `J`, and the name of the third number

**The definition is `J = H·N + (k/2)·log2(N)`.** That is what the `J` line prints and what a change is
judged on.

`H·N + 8V` is the other estimate of the same model term, and the run prints it beside `J` as `J store` and
as `L`. It is a different number: on the reference, `L` is 3,233,753.3 bits and `J` is 3,248,040.8.

The third one has its own name now: **`L_xz`** is the checkpoint compressed with `xz -9`, times eight. On
the reference, `ckpt/C20.bin` (54,904 bytes) compresses to 52,208 bytes, so `L_xz = 417,664` bits. The
binary never prints it; it is a hand-run measurement of the file on disk, and it is smaller than either
printed number because `xz` finds structure the run's own accounting does not.

A number is quoted with the definition it is on. An arm comparison publishes `J` on the formula above and
`L_xz` beside it, never one in place of the other.

| arm | `k` | `H` | `J` | `L_xz` |
| --- | --- | --- | --- | --- |
| the tables (reference) | 6,860 | 2.7031 | 3,248,010.4 | 417,664 |
| the bits on the triangle | 6,060 | 3.5769 | 4,267,532.2 | 368,992 |
| the point encoding | 6,060 | 3.6038 | 4,299,166.5 | 368,704 |

Evaluated on `H` as printed, four decimals. The run uses the unrounded mean, which is why the reference's
printed `J` is 3,248,040.8 and the table says 3,248,010.4: 30.4 bits of rounding, not a second definition.

## The law this `J` is read by

`specs/state-law.md` is **the state law**: `ΔJ = N·ΔH + (log2(N)/2)·Δk`, the price of one cell
`log2(N)/(2N)` bits a position, and the condition under which a change pays for its cells. It is not the
destiny law, which is about the cycles and tails of a deterministic map and is a different object.

## The reserved corpus

`corpus/book_eval_clean.txt` (1,176,000 bytes, sha256
`9ee54ae97d2e3ae1e6c876dbce680139165097665e3e88106eb8c58e848f76c8`) is the held-out. **No run trains on
it.** It is the text `EVAL` names when a number is published, and the reference line above is the run
every arm is compared against.

`corpus/book_train.txt` is the training text. `corpus/alphabet_book.txt` is the declared alphabet, one
`U+XXXX` a line in order of first appearance, and it is read as declared rather than rebuilt from the
corpus: a different alphabet on the same weights gives a different number.

**One declaration for every slice of the corpus.** `ledger alphabet TEXT OUT.txt` writes the declaration
from a text, and it is written from the **largest** text and passed to every slice: a slice carries fewer
symbols than the whole, so an alphabet generated per slice would make the small end of a curve a model
with a different input. A symbol a slice does not carry is a row with a zero count, which is the right
number and not a missing one. The corpus of 31 December 2026 declares **95 symbols** - 161 distinct
characters in the books, 150 after the typographic fold, 95 after the letters with a diacritic, the
pilcrow and the pound sign are folded to ASCII - and at 95 symbols a span packs at `ceil(log2 95) = 7`
bits a symbol, nine symbols to a `u64`.

## What is not here

There is no script in this tree that runs the reference path and an arm and produces `H`, the compressed
checkpoint and `J` in one command. Every run is assembled from the environment, and this file plus the
log entry is what records it. A published number without its line is not reproducible and should not be
quoted.
