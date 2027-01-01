# Working in this tree

The commits are the record. Each one says what it changed, what it measured and what it dropped, and a number is only a
result when the line says what it was measured on.

## What a number here has to carry

A number here is a run, and a run carries three things beside it: the `sha` of the code it was measured on, the seeds
it was measured on, and the command that reproduces it. A number that has all three is a result. A number that does
not is marked, beside itself and not sixty lines away, as the record of what the tree measured then, and it decides
nothing.

**The corpora are not in this tree**, and `.gitignore` says why: the book and the checkpoints are the owner's files.
The book is pinned by `sha256` and the repository's own text by the `sha` it was read at, so a reader who has the
files can reproduce a number and a reader who does not cannot. Every table below says which of the two it is.

## Every number here is a cell, and a cell is six bits

`src/bin/net.rs` reads the text as `cells = byte >> 2`, and `PIXEL = CHANNELS * LEVELS = 6` (`src/net.rs`) is the cell
the window holds and the price is divided by. **So every price in this file is bits a cell, and a cell is a byte's top
six bits: the two low bits are modelled by nothing and are paid a bit each.**

The `6` is the default and not the only value: `CHANNELS` and `LEVELS` are each defined twice in `src/net.rs`, `3 x 2`
without the `bits` feature and `1 x 1` under it, so every figure here is bits a six-bit cell and the `+2` is the
default's arithmetic.

A figure for the whole byte is the figure here plus `2`, and this table is that arithmetic for the numbers this file
quotes:

**Carries:** no code `sha` and no seeds were recorded with these figures, and they were measured before `a912059`.
They are the arithmetic of the cells for the numbers this file quotes, and a reader cannot re-run one from this tree.

| figure here | what it measures | per byte |
| --- | --- | --- |
| `3.2731` | the book at the default `0.00125`, `8` units | `5.2731` |
| `3.1804` | the book at `16` units | `5.1804` |
| `3.0971` | the book at `32` units | `5.0971` |
| `3.4560` | the book at `0.01` | `5.4560` |
| `4.1545` | the book at `0.05` | `6.1545` |
| `3.2776` / `3.2873` | the book at `0.005` / `0.0025` | `5.2776` / `5.2873` |
| `3.3048` | the source | `5.3048` |
| `3.0842` | the tree | `5.0842` |
| `4.7456` | the blind arm | `6.7456` |
| `3.5185` | the `64 x 64` Markov over the same cells | `5.5185` |

**The `+2` is on the price and on nothing else.** `8V` is the model's store in bytes and a byte is eight bits
whatever the cell is, so it does not move. A difference between two arms measured on the same cell does not move either,
because both sides carry the same `+2`. What moves is one number: the price of one arm, when it is quoted per byte.

**The comparisons in this file do not move with the `+2`.** The Markov is a first-order model over the same six-bit
cells (`symbols = 1 << PIXEL`, `src/bin/net.rs`), so its price and the model's are both bits a cell and both are `+2` on
a byte. What would move is a sentence comparing this model to something measured on eight bits, and there is none here:
the `u8` and `u16` in the Markov rows are the width of a count and not the width of a cell.

**`0.2546` in the Markov row is `8V/N` and `V` is `8192` bytes**: the `64 x 64` table at two bytes a count,
`65536 / 257493 = 0.2546`, and the `u8` row's `0.1273` is the same table at one byte, `32768 / 257493 = 0.1273`. Both are
the column's own arithmetic and not a printed line; `LINE-BIGRAM` prints the price and nothing about its table's size.

**`3.6458` is not a separate measurement.** It is the Markov's `J`: its price `3.5185` plus its table's `8V/N`, which is
`32768 / 257493 = 0.1273`, and the `paid for saturating` column beside it prints that term. The `64 x 64` table is the
`4096` bytes the paragraph below names.

## The order of the arithmetic, measured

The head adds a term for the place a cell sits at, and it used to be written as one expression. This file claimed the
order of those additions was part of the model: a rounding difference of `1e-16` said to move the taught price from
`3.7245` to `3.8671` bits a pixel. **That was measured and it is zero.** Two builds of the same tree at `4193d3e`,
differing only in whether the place term is summed in a local and added once or added to the score an axis at a time,
give the same taught and held-out prices to four decimals on all three seeds on the tree and on the book:

```
tree    taught 2.2911 / 2.3176 / 2.2875, held out 3.0782 / 3.1417 / 3.0328, both builds
book    taught 3.2168 / 3.2347 / 3.2123, held out 3.2578 / 3.2959 / 3.2655, both builds
```

The ranges those would have to beat are `0.1089` and `0.0381`, so the difference is a thousand times smaller than the
noise and not a rule. The commit said to have fixed the order, `f98a8be`, gives the same number as its parent seed for
seed, which is what a change that does nothing looks like. A refactor should still keep the order it had, so that two
runs of the same thing are the same run, but this is not where the model's price is decided.

Both tasks are run before and after any change to the model.

```
line   level with a first-order Markov, not ahead of it: 224 bytes against 8 kilobytes, see "The opponent's bytes"
```

`224` is arithmetic and not a run: `8 * 18 + 8 + 8 * 6 + 6 + 6 * 2 + 6` at eight units, the filter and the head,
against the `u16` Markov's `8192`. The tree and cat figures this block carried - `3.0842`, `4.7456`, `0.4627`,
`0.5960` - were measured before the initialisation moved at `a912059`, and neither corpus is in this tree, so they
cannot be re-run on the code they would be printed beside. They are measurements and not arithmetic, so they are not
deleted: they sit in "Numbers" as the record they are, under a sentence that says what they are.

## What a run can see

The node count is a measurement with a floor, and the floor is a number. On `SET=150 NODES=400`, over forty seeds with
fresh weights each, the learned arm costs `37.2` to `39.9` nodes a problem on the thirty-seven seeds whose `LESSON` line
reads `top one 220 (0.9778)` - a spread of `1.5%`. That is the smallest difference one run of that setting can show; below
it the line is reading the draw and not the change.

The other three seeds read `218`, `213` and `213` and cost `42.8`, `40.7` and `42.3`, `10.2%` above the rest. A twentieth
seed outside that sweep reads `172` and costs `51.4`, `35%` above. Across all forty-one the correlation between the
`LESSON` top one and the node count is `-0.923`, so the number that says a seed is a bad draw is printed before the
measurement and is not read off it.

**The rule, written before it was applied:** a seed whose `LESSON` top one is below `220` is dropped, and `220` of `225` is
the ceiling - five states are never right. On the thirty-seven that pass, a `1%` difference in the learned arm needs `17`
seeds; without the filter it needs `479`.

**The `220` ceiling is measured on `SET=150 NODES=400`; refit the filter on whatever setting you are publishing from.**

The setting the prices in this file are published from is the one that matters, and its floor is not the same one. On
`SET=300 NODES=2000`, over forty seeds with fresh weights each, the ceiling is `top one 445` of `450`, and the thirty-three
seeds that reach it cost `37.7` to `42.0` nodes a problem - a spread of `2.4%`, mean `39.44`. The seven that fall short
cost `42.6`, `42.7`, `54.5`, `39.3`, `44.2`, `42.4` and `47.1`: six of the seven are worse than the band and one, at
`39.3`, is inside it, so the filter is right six times in seven here. The correlation between the top one and the node
count is `-0.765` over the forty, weaker than the `-0.923` at the smaller setting.

So the floor at the published setting is `2.4%` and a `1%` difference needs `43` seeds through the filter and `410`
without it. A comparison on three seeds cannot read anything this file calls a difference.

**Every number below that is not a run reported beside its own seed was measured on the sequential draw, before the
initialisation moved.** Each model used to draw its weights from one `stream(seed)` in the order they sit, so a change of shape
shifted every number after it. The weights are now drawn at their own addresses, the stream is gone, and the same seed draws a
different model: re-running any line here gives a different number. These are the record of what the tree measured then and not
of what it measures now, and none of them has been re-measured on the new draw.

## Numbers

**Every number in this file that was measured on a single seed is a mean waiting to be written.** The tree's held-out
price was `5.2724` on seed 24301, `4.5530` and `4.6703` on two others, and `3.3469` at a learning rate of `0.01` instead
of `0.05`: one seed at one rate was never a reading of the model. That was a method fault and not a wrong digit.

**The tree and the cat task as this file last measured them, before the initialisation moved:** measured before
`a912059`, on a corpus that is not in the tree - this is a record and not a number that can be reproduced.

```
tree   held out 3.0842 bits a pixel over three seeds at the default rate (3.0782 / 3.1417 / 3.0328, range 0.1089), V 512,
       against the blind arm's 4.7456
cats   the pyramid path, mask IoU 0.4627 over three seeds at `RATE=0.02` (0.5418 / 0.4573 / 0.3891, range 0.1527)
       against the fixed middle square's 0.5960, V 496
```

**The three seeds are not named anywhere in this file, and a mean over unnamed seeds is a mean nobody can re-run.** The
tables below give three values and a range and never the seeds they came from. Every figure in them is marked here as
unreproducible until the seeds are written beside it: the book's `8`-unit row is `3.2800` with the mean `3.2731` and the
range `3.2578 / 3.2959 / 3.2655`, and a run at the code's own default seed `24301` with the conditions this file states
gives `3.2977` on the whole held-out and `3.3432` on the test third, both above the top of that range. What does
reproduce is the harness: the `u16` Markov prints `2.8736` at that seed, which is the figure in the table, so the corpus
and the run are right and what is missing is the seed list.

**A number with no mean over three seeds and no range beside it is history, not a result.** It stays in this file only
where it is marked as the record of what was measured then, and it never decides anything: the cat task's closing
number was one seed, `0.5418` against a fixed square's `0.6046` - the number the old specification carried, not one
this file ever held - and the mean over three seeds is `0.4627` against
`0.5960` - the same verdict with 2.7 times the gap. The line's own `0.5298` was one seed too.

Every number is printed with the set it was measured on, and with the seed, the text, the set, the window and the rate
on the same line: a number that cannot be reproduced is not a number. An in-sample number says `in-sample` on the line itself. Every
model number is printed beside the arm it has to beat, on the same windows, with the blind arm's rates read off the
teaching rows and never off the rows being measured.

## The geometry is a shape, not a side

A window carries the extent of each axis - `[samples]` for a sound, `[side, side]` for an image, `[rows, cols, frames]`
for a film - and the bit a cell sits at is the mixed radix of that shape with the last axis fastest. A filter's length is
`pfilter(axes)`. Nothing may assume two axes.

## The rate is not a detail

The learning rate a task ships with is a measured quantity, not a default. Both corpora this file measures on are
named here and are reproducible byte for byte:

```
book    Pride and Prejudice, Project Gutenberg ebook #1342, plain text UTF-8, 772,479 bytes,
        https://www.gutenberg.org/cache/epub/1342/pg1342.txt,
        sha256 db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883
source  this repository at ae33d91, src/net.rs (88,713 bytes) followed by src/bin/net.rs (288,420 bytes),
        377,133 bytes, sha256 df16b3a71558e447132d2354954564d00903bd7e4710f1d3e0164d5adb55bc98
```

On the book, three seeds each, six epochs, eight units, a window of `15` cells:

**Carries:** the book is pinned above, the seeds are not recorded, and the code `sha` is not recorded - the sweep
predates `a912059`. The command is `MODE=line` with `RATE` as the row, `UNITS=8`, `EPOCHS=6` and a window of `15`
cells.

```
rate     price    range    J        against the 8-bit Markov's J of 3.6458   against the 16-bit one of 3.1282
0.05     4.1545   0.7156   4.1615   +0.5157                                  +1.0333
0.01     3.4560   0.1089   3.4629   -0.1829                                  +0.3347
0.005    3.2776   0.0266   3.2845   -0.3613                                  +0.1563
0.0025   3.2873   0.0585   3.2943   -0.3515                                  +0.1661
0.00125  3.2731   0.0381   3.2800   -0.3658                                  +0.1518
```

`0.005` to `0.00125` is a plateau **on this corpus**: the price moves `0.0045` across the two, which is smaller than the
range across seeds (`0.0381`), so neither rate is a bottom and the two are one level. The same sweep on the source has
not reached that plateau at `0.00125`: there the model's `J` is `3.3191` against the 8-bit Markov's `4.0898` and the
16-bit one's `3.5895`, so it is ahead of the opponent on `J` while the price itself is still falling with the rate.
Both corpora are named above.

The default the code shipped with was `0.05`, and where that number came from is not recorded anywhere in this tree. It
is `0.00125` now, by the plateau above, in both the one-axis and the tree paths. Measured at the new default with no
`RATE` set: the book `3.2731` over three seeds (`3.2578` / `3.2959` / `3.2655`), the source `3.3048` (`3.2929` / `3.3039`
/ `3.3176`), and the tree `3.0842` (`3.0782` / `3.1417` / `3.0328`, range `0.1089`) against `3.1665` at `0.01` and a
blind arm of `4.7456`. The rates left where they were: the pyramid and cats paths at `0.02`, which is the rate those
were measured at, and the arithmetic path at `1.0`, which is a different scale altogether.

So the rate the code shipped with until now was ten to forty times the plateau on the book, and on the tree the
difference between `0.05` and `0.01` was `1.66` bits a pixel (`4.8319` against `3.1665`). Every number in this file
measured at `0.05` is a number measured at a rate that was too big, and is worth re-measuring.

## The opponent's bytes

A comparison that prices the model's bytes and not the opponent's is not a comparison, and three numbers in this file
have already turned over on that missing column. The one-axis Markov is a `64 x 64` table of counts; the repository
charges eight bits a cell, so the main comparison is against `4096` bytes whose counts saturate at `255`. Measured on
both corpora - the model at `0.00125`, three seeds, six epochs, eight units, a window of `15` cells - with each arm
priced on the held cells and charged for its own bytes:

**Carries:** `N` is on every row, the seeds are not recorded, and the code `sha` is not recorded. The command is the
one above with the counter width as the arm.

```
corpus   N        arm         price    V a cell   J        the model's J   gap
book     257493   Markov u8   3.5185   0.1273     3.6458   3.2800          -0.3658
source   125711   Markov u8   3.8291   0.2606     4.0898   3.3191          -0.7707
book     257493   Markov u16  2.8736   0.2546     3.1282   3.2800          +0.1518
source   125711   Markov u16  3.0682   0.5213     3.5895   3.3191          -0.2704
```

Beside those gaps, what the saturation cost the opponent and what the narrower counter saved it:

**Carries:** the same run as the table above; the two columns are differences of its rows and not a second
measurement.

```
corpus   price paid for saturating (u16 to u8)   bytes saved by it
book     +0.6449                                 0.1273
source   +0.7609                                 0.2606
```

The saturation costs the Markov five times and three times what the narrower counter saves it, so the gap on `J` is
arithmetic and not capability. `u16` and `u32` give exactly the same price on both corpora - the largest count is
`25376` and `51728` and neither reaches `65535` - so `u16` is the cheaper way to buy the same predictor, and the choice
between `u8` and `u16` is the choice between a different predictor and a cheaper one.

**The model is level with a first-order Markov, not ahead of it: `224` bytes level with `8` kilobytes.**

## Capacity was hidden by the rate

An earlier sweep of the units on the book, run at the rate the code shipped with, said capacity was not the problem. It
was wrong, and the rate was what hid it: at `0.00125` every doubling of the units still pays. Three seeds each, six
epochs, a window of `15` cells, on the book:

**Carries:** three seeds each, six epochs, the default rate, window `15`; the seeds are not recorded and the code
`sha` is not recorded.

```
units   price (three seeds)              mean     range    V      V a cell   J
8       3.2578 / 3.2959 / 3.2655        3.2731   0.0381   224    0.0070     3.2800
16      3.1726 / 3.1779 / 3.1907        3.1804   0.0181   424    0.0132     3.1936
32      3.0928 / 3.0931 / 3.1055        3.0971   0.0127   824    0.0256     3.1227
```

From `8` to `32` units the price falls `0.1760` and `J` falls `0.1573` while the extra bytes cost `0.0186`: each bit
paid for in units came back nine. The fall per doubling - `-0.0927`, then `-0.0833` - has not started to bend, and the
range narrows as the units grow, so nothing measured here shows where capacity stops mattering. At `32` units the model
is level with the 16-bit Markov (`3.1227` against `3.1282`) on `824` bytes against `8192`.

The lesson is not about units. A parameter that is measured at the wrong rate is measured at the wrong point in the
curve, and every sweep on top of it reads the rate's ceiling as the model's. The units were "not the problem" for as
long as the rate was the problem.

The whole book cannot carry the larger counts inside one measurement window, so the top of the sweep runs on a fixed
slice: the first `150,000` bytes of the book, `sha256
2b263735689bf74d8db86048a15d00d142ab1e6bcc058f538a6a953f911b83f9`, `50000` held-out cells. Every point in this table is
on that slice and none of them is comparable to a number on the whole book; what the slice locates is where the curve
bends, which is a property of the model and not of the length of the text.

**Carries:** the slice is pinned by `sha256` above, three seeds a row, the seeds themselves are not recorded, and the
code `sha` is not recorded.

```
units   price (three seeds)              mean     range    V      V a cell   J        fall     bytes    net
8       3.2969 / 3.3307 / 3.3066        3.3114   0.0338   224    0.0358     3.3472   -        -        -
16      3.1849 / 3.1886 / 3.2153        3.1963   0.0304   424    0.0678     3.2641   -0.1151  +0.0320  -0.0831
32      3.1069 / 3.1227 / 3.1343        3.1213   0.0274   824    0.1318     3.2531   -0.0750  +0.0640  -0.0110
64      3.0755 / 3.0621 / 3.0705        3.0694   0.0134   1624   0.2598     3.3292   -0.0519  +0.1280  +0.0761
128     3.1455 / 3.0741 / 3.1084        3.1093   0.0714   3224   0.5158     3.6251   +0.0399  +0.2560  +0.2959
```

The fall per doubling shrinks - `-0.1151`, `-0.0750`, `-0.0519` - and then stops: at `128` units the mean is `0.0399`
above `64`, and the range at `128` (`0.0714`) is wider than that rise, so the price has stopped falling rather than
turned up. On `J` the bend is between `32` and `64`: past `32` the extra bytes cost more than the bits they buy.

The bend in `J` sits lower on this slice than it will on the whole book, because the bytes are charged against `50000`
held-out cells here and `257493` there: a doubling from `32` to `64` costs `0.1280` of `J` on the slice and `0.0249` on
the whole book. So the prediction, written before it is measured, is that on the whole book `64` still pays (`-0.0519`
against `0.0249`) and `128` still does not, which puts the bottom at `64`.

The same three points at three epochs instead of six - three seeds each, the same rate and window:

**Carries:** as the table above, at `EPOCHS=3`; the seeds are not recorded and the code `sha` is not recorded.

```
units   price at six epochs   price at three epochs   range at three
8       3.2731                3.2820                  0.0474
16      3.1804                3.1803                  0.0221
32      3.0971                3.1042                  0.0042
```

Two of the three differences are inside the range across seeds; the third, `0.0071` at `32` units against a range of
`0.0042`, is a tenth of the `0.0761` the doubling from `16` to `32` buys. So the epoch count is not a variable in this
range: a sweep buys more points by spending its time on units rather than on epochs. The per-doubling fall in price at
three epochs goes `-0.1017` then `-0.0761` while the bytes cost `0.0062` then `0.0124`, so `32` is still buying
`0.0637` of `J` for its doubling and nothing measured here has bent.

## The cat task, and the rate that does not transfer

The one-axis task wanted a rate ten to forty times smaller than the one the code shipped. The cat task wants the
opposite, and the sweep is here because a lesson learned on one task is not a rule for another. Both paths, `IMAGES=60`,
three seeds each, the fixed middle square as the arm to beat:

**Carries:** `IMAGES=60`, three seeds a row, the seeds are not recorded, and the code `sha` is not recorded - the
sweep predates `a912059` and the mask IoU is the arm's own number.

```
path                      rate      mask IoU (three seeds)              mean     range
pyramid (PYR=1)           0.02      0.5418 / 0.4573 / 0.3891            0.4627   0.1527
pyramid (PYR=1)           0.005     0.1685 / 0.4093 / 0.4453            0.3410   0.2768
pyramid (PYR=1)           0.00125   0.5197 / 0.4506 / 0.1053            0.3585   0.4144
one window (MODE=cats)    0.02      0.4788 / 0.4001 / 0.3054            0.3948   0.1734
one window (MODE=cats)    0.005     0.4978 / 0.3388 / 0.3567            0.3978   0.1590
one window (MODE=cats)    0.00125   0.2354 / 0.0018 / 0.0031            0.0801   0.2336
```

The fixed middle square scores `0.5960` on the pyramid path's images, so the model loses on `mask IoU` at every rate
and loses most at the smallest. On the pyramid path `0.02` is the best of the three; on the one-window path `0.005` is
highest at `0.3978` against `0.3948`, a difference inside its own range, so the two are one level there, and `0.00125`
collapses that path to `0.0801`. The cat task learns in four epochs over sixty images, so a small step is a model that has not learned
rather than a model that has learned carefully.

Two numbers the record carried for the cat task were one seed each: `0.5418` on the pyramid path and `0.5298` on the
one-window path. Both were the best of their three seeds, and the middle square the old specification carried
(`0.6046`) is not what the code computes now (`0.5905`) after the shape and filter changes, so that comparison cannot be
reproduced on this tree at all.

`0.5905` is the one figure here that claims to be the present, and it carries no `sha`: until it is measured again on a
named commit it is a record too.

The verdict stands and the gap was understated: `0.1333` rather than `0.0487`, which is 2.7 times.
