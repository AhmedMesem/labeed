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

## The third `L`: a compressed checkpoint

The arm entries in `labeed-model-log.md` use `L` for something else: **the checkpoint compressed with
`xz -9`, in bytes times eight**, and they compute `J = H·N + L` from it. On this reference that is
`ckpt/C20.bin` (54,904 bytes) compressed to 52,208 bytes, so `417,664 bits`.

That is neither of the printed numbers: the printed `L` on this run is `3,233,753.3` bits and the printed
`J` is `3,248,040.8`. Both are real measurements of different things:

- the printed `L` is what the run itself charges for the store, in whole bytes, on the same line as `J`;
- the compressed checkpoint is a hand-run measurement of the file on disk, and it is smaller because
  `xz` finds structure the run's own accounting does not.

An arm comparison that quotes `J = H·N + L` with the compressed size is comparing runs on that third
definition. It is a valid comparison as long as it says so, and it is not the `J` the binary prints. When
a number goes into the log, say which of the three it is.

## The reserved corpus

`corpus/book_eval_clean.txt` (1,176,000 bytes, sha256
`9ee54ae97d2e3ae1e6c876dbce680139165097665e3e88106eb8c58e848f76c8`) is the held-out. **No run trains on
it.** It is the text `EVAL` names when a number is published, and the reference line above is the run
every arm is compared against.

`corpus/book_train.txt` is the training text. `corpus/alphabet_book.txt` is the declared alphabet, 27
lines of `U+XXXX` in order of first appearance, and it is read as declared rather than rebuilt from the
corpus: a different alphabet on the same weights gives a different number.

## What is not here

There is no script in this tree that runs the reference path and an arm and produces `H`, the compressed
checkpoint and `J` in one command. Every run is assembled from the environment, and this file plus the
log entry is what records it. A published number without its line is not reproducible and should not be
quoted.
