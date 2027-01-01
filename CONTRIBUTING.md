# Working in this tree

The commits are the record. Each one says what it changed, what it measured and what it dropped, and a number is only a
result when the line says what it was measured on.

## Every price here is a cell, and a cell is six bits

`src/bin/net.rs` reads the text as `cells = byte >> 2`, and `PIXEL = CHANNELS * LEVELS = 6` (`src/net.rs`) is the cell
the window holds and the price is divided by. **So every price in this file is bits a cell, and a cell is a byte's top
six bits.** A reader takes "bits a pixel" for bits a byte; a cell is one byte of text, so a printed price is the model's
cost of the six bits it reads from that byte and says nothing about the two it does not read.

**The two bits the cell drops are not a `+2` on the price.** The encoder throws them away and the decoder this tree uses
puts `01` back (`src/bin/rep.rs`), so a byte comes back whole only where it ended in `01`: in the rep run `28` of `52`
bytes came back, share `0.5385`, and the two texts are not hit equally: `ROUNDTRIP|en|bytes 20|survived 8` and
`ROUNDTRIP|ar|bytes 32|survived 20`.

**Both directions are in the tree's own lines.** A text whose every byte ends in `01` comes back from the cells alone, so
the representation carries twelve bytes in `72` bits where the bytes are `96`, and the six-bit cell is cheaper there and
lossless.

**The run's own line for the representation**, one run of `cargo run --release --bin rep` on the tree that is here,
which reads no file and takes no seed: `J|bytes 52|bits a byte 8|J 416 bits|J per byte 8.0000|the cell is 6 bits of a
byte and the other 2 are paid again`. Eight bits a byte: six in the cell and two the decoder puts back. The four lines
quoted above are from that same run.

**So a price here is the price of the cells and nothing more.** It is the model's cost of predicting the next six bits;
it is not a claim that a byte of text travels in `3.2731` bits. A sentence about what a byte costs has to name the
encoder and the decoder beside it, because the two bits are thrown away on the way in and invented on the way out.

**The comparisons in this file do not move.** The Markov is a first-order model over the same six-bit cells (`symbols =
1 << PIXEL`, `src/bin/net.rs`), so its price and the model's are the same kind of number on the same cell, and the arms
are compared on the same windows.

**`3.6458` is not a separate measurement.** It is the Markov's `J`: its price `3.5185` plus its table's `8V/N`, which is
`32768 / 257493 = 0.1273`, the term the `paid for saturating` column beside it prints.

**Under `--features bits` the cell is one bit** (`Cargo.toml`): `CHANNELS`, `LEVELS` and `PIXEL` are one, a price there
is bits a bit, and `LINE-BYTE` prints the same three arms a byte at a time. Nothing in the tables below is measured
under it; the default build is the six-bit cell.

## Every table here names its seeds: `24301`, `1`, `2`

**Every figure in the tables below was measured before `#566`** (`keyed-init`), which moved the initialisation from
`stream(seed)` to `draw(seed, address)`. The three seeds are `24301`, `1` and `2`, and a row's three values are in that
order.

**The corpora are not in this tree**, and `.gitignore` says why: the book and the checkpoints are the owner's files.
The book is pinned by `sha256` and the repository's own text by the `sha` it was read at, so a reader who has the
files can reproduce a row and a reader who does not cannot. That is a property of the tree and not a fault of the row.

The numbers reproduce exactly on `6b7862a`, the tree they were measured on: the book's `8`-unit row at `24301` / `1` /
`2` is `3.2578` / `3.2959` / `3.2655`, mean `3.2731`, range `0.0381`, and the `u16` Markov prints `2.8736` at all three.
`#566` is what moved them on `main`, not the measurement: at `24301` on `5f31150` the same row reads `3.2977` on the
whole held-out and `3.3432` on the last third, against `3.2578` on the tree it was measured on.

**Every number in this file is published with the seeds it was measured on and with the kind of measure it is** - a
mean, a range, a standard deviation, or one run named as one. A figure with neither is not a result, whatever it is
worth.

**The two held-out lines are not the same measurement.** `LINE-MIX-ALL` prices the whole held-out set, and it is the
only line that does; `LINE-TEST` prices the last third of it, read once at the weight the tuning half chose. A figure is
the held-out price only if it says `LINE-MIX-ALL`.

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

Both tasks are run before and after any change to the model:

```
line   level with a first-order Markov, not ahead of it: 224 bytes against 8 kilobytes, see "The opponent's bytes"
```

`224` is arithmetic and not a run: `8 * 18 + 8 + 8 * 6 + 6 + 6 * 2 + 6` at eight units, the filter and the head,
against the `u16` Markov's `8192`. The tree and cat figures this block carried are measurements and not arithmetic, so
they are not deleted: they sit in "Numbers" as the record they are, under a sentence that says what they are.

## What a run can see

The node count is a measurement with a floor, and the floor is a number. On `SET=150 NODES=400`, over seeds `1..40`
with fresh weights each, the learned arm costs `37.2` to `39.9` nodes a problem on the thirty-seven seeds whose `LESSON`
line reads `top one 220 (0.9778)` - a range of `7.3%`, and a standard deviation of `0.553` on a mean of `38.05`, which
is `1.5%` of the mean. That standard deviation is the smallest difference one run of that setting can show; below it the
line is reading the draw and not the change.

The other three seeds - `27`, `35` and `39` - read `218`, `213` and `213` and cost `42.8`, `40.7` and `42.3`, `10.2%`
above the mean of the thirty-seven. A seed outside that sweep, `90`, reads `196` and costs `50.0`, `31%` above it. Across
the forty-one - seeds `1..40` and `90` - the correlation between the `LESSON` top one and the node count is `-0.928`, so
the number that says a seed is a bad draw is printed before the measurement and is not read off it. **The section first
printed `-0.923`, on a point that read `172` and cost `51.4`; no seed at this setting does, so the figure moved with the
point and not with the measurement.**

**The rule, written before it was applied:** a seed whose `LESSON` top one is below `220` is dropped, and `220` of `225` is
the ceiling - five states are never right. A `1%` difference in the learned arm needs `7.84 × (σ / 1%)²` seeds, which is
`17` on the thirty-seven that pass (`σ` `1.45%` of the mean) and `76` on all forty (`σ` `3.10%`). The `479` this paragraph
first printed was on a spread the tree does not measure: the unfiltered spread is `3.10%`, `2.14×` the filtered one and
not the `5.3×` that `479 / 17` implies.

**The `220` ceiling is measured on `SET=150 NODES=400`; refit the filter on whatever setting you are publishing from.**

The setting the prices in this file are published from is the one that matters, and its floor is not the same one. On
`SET=300 NODES=2000`, over seeds `1..40` with fresh weights each, the ceiling is `top one 445` of `450`, and the
thirty-three seeds that reach it cost `37.7` to `42.0` nodes a problem - a standard deviation of `0.920` on a mean of
`39.43`, which is `2.33%` of the mean. The seven that fall short - seeds `8`, `17`, `27`, `29`, `34`, `35` and `39` -
cost `42.6`, `42.5`, `54.4`, `39.3`, `44.2`, `42.4` and `47.1`: six of the seven are worse than the band and one, at
`39.3`, is inside it, so the filter is right six times in seven here. The correlation between the top one and the node
count is `-0.764` over the forty, weaker than the correlation at the smaller setting.

So the floor at the published setting is `2.33%` and a `1%` difference needs `43` seeds through the filter and `405`
without it. A comparison on three seeds cannot read anything this file calls a difference.

**Every number below that is not a run reported beside its own seed was measured on the sequential draw, before the
initialisation moved.** Each model used to draw its weights from one `stream(seed)` in the order they sit, so a change of shape
shifted every number after it. The weights are now drawn at their own addresses, the stream is gone, and the same seed draws a
different model: re-running any line here gives a different number. These are the record of what the tree measured then and not
of what it measures now, and none of them has been re-measured on the new draw.

## The lesson is measured from a file, and the line says which

**A run that learns opens `memory.bin` if it is there and writes it when it ends** (`WEIGHTS`, `src/bin/net.rs`), so a
second run starts from the lesson the first one left. The same twelve seeds give `hit@1` before the lesson `0.0383` from a
file that is not there and `0.9806` from one that is - `SET=300 RATE=1 LR=0.05 STEPS=4000` on the easy set, seeds
`1..12`, `scorer loaded`, a mean over the twelve: the lesson is then measured against its own result and reads as if it
did nothing. So a run whose numbers are quoted starts empty, and the lines that price the lesson say which it was:
`LESSON` at `scorer {scorer_state}` and `LESSON-ORDER` carry `scorer fresh`, `scorer loaded` or `scorer none`, which is the
state of the scorer's section of the file when the line printed - `none` when `ORDER=net` loads no scorer at all. The two
stage lines - the net's lesson from the floor and from the search - price the weights and carry no scorer cell.

The lesson, on `SET=300 RATE=1 LR=0.05 STEPS=4000` at the easy set, seeds `1..12`, a fresh file each run: `hit@1` goes
from `0.0383` (sd `0.0624`, se `0.0180`) to `0.9796` (sd `0.0321`, se `0.0093`), a change of `+0.9413` a seed (se
`0.0188`) and the right sign on `12` of `12`. The whole-order distance goes from `0.5017` (se `0.0188`) to `0.3121` (se
`0.0059`), `-0.1896` a seed (se `0.0209`), right sign on `12` of `12`. The floor's own move sits at `12.3` of `24` before
the lesson and `1.05` after.

**A count of distinct top moves is not the number of orderings.** On `c8a575c` at `SET=300 EPOCHS=1 STORE=0`, the top move
is confined to `11` of `24`, and the order itself does change with the state: `288` distinct full orderings over `300`
distinct states. `hit@1` on the same run is `0.9889` on the teacher path and `0.495` / `0.522` on tree states, seeds `1`-`3`.
A top-one count cannot exceed `24` - it reaches `8`-`10` on random points in two dimensions and `22`-`24` in eight or more
- so it says nothing about the state and it is never read as `D`, the count of full orderings.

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

**A number with no mean over three seeds and no range beside it is history, not a result.** It stays in this file only
where it is marked as the record of what was measured then, and it never decides anything: the cat task's closing
number was one seed, `0.5418` against a fixed square's `0.6046` - the number the old specification carried, not one
this file ever held - and the mean over three seeds is `0.4627` against
`0.5960` - the same verdict with 2.7 times the gap. The line's own `0.5298` was one seed too.

Every number is printed with the set it was measured on, and with the seed, the text, the set, the window and the rate
on the same line: a number that cannot be reproduced is not a number. An in-sample number says `in-sample` on the line itself. Every
model number is printed beside the arm it has to beat, on the same windows, with the blind arm's rates read off the
teaching rows and never off the rows being measured.

**A number also carries the `sha` it was measured on and the command that reproduces it, or it says it cannot.** The set,
the seed, the text, the window and the rate are not enough on their own: the same seed draws a different model on a
different `sha`, and a run in a directory that already holds `memory.bin` is not the run in an empty one - `hit@1` reads
`0.0383` from no file and `0.9806` from a file a run left (`SET=300 RATE=1 LR=0.05 STEPS=4000`, easy set, seeds `1..12`,
`scorer loaded`, both means over twelve). So every number here has a `sha`, the seeds, and the command
beside it, or it is marked beside itself as the record of what the tree measured then. A number with neither is not
carried, however right it looks.

## A citation is a sha and a name; a line number is optional

**A commit message cites a `sha` and a symbol's name** - `Net::features`, `alone`, `mcts` - and a line number only when
the number carries the `sha` it was read at. `#611` cited `src/bin/net.rs:1473` for `alone`'s call site and the same file
read `1570` less than half an hour later: the content was right and the number was already old, and the next commit made
it false without touching the sentence. A number with its sha stays right - `src/bin/net.rs:1473@40b0c3b` names one
place for good - and a number without one is a claim about a file that moves.

**This is the numbers' rule, applied to places.** A figure without the condition it was measured under is not a figure,
and a line without the sha it was read at is not a place. The name is the thing that does not move: `alone` is a
function in this tree until someone renames it, and a reader who has the sha and the name finds it at any line.

## The geometry is a shape, not a side

A window carries the extent of each axis - `[samples]` for a sound, `[side, side]` for an image, `[rows, cols, frames]`
for a film - and the bit a cell sits at is the mixed radix of that shape with the last axis fastest. A filter's length is
`pfilter(axes)`. Nothing may assume two axes.

**The shape's own price is `16` bits, and `19` under `bits`.** A shape is a description, and `J` charges the store and the
answer and not the description: `8V` is the weights, and `bytes()` reads none of the shape's names. Priced by one written
rule, in `tests/shape.rs` - a value counts if no other counted value fixes it; it costs `ceil(log2 v)` bits, the bits it
takes to name one value out of `v`; a derived value costs nothing, because its formula is the program, carried once and not
once a model; and the rates are values a run picked - the shape is `16` bits: `STEPS` 6 (`3`), `HIDDEN` 2 (`1`), `REPEATS`
3 (`2`), `ANSWERS` 2 (`1`), `SIDE` 15 (`4`), `CHANNELS` 3 (`2`), `LEVELS` 2 (`1`), `PATCH` 3 (`2`). The bit cell is `19`:
`SIDE` 120 costs `7` and `PATCH` 24 costs `5`, and the one channel and the one level cost nothing, so the bit cell is three
more bits of shape for the same fifteen bytes of context. `BITS` 8 (`3`, the machine's byte) and `VARS` 4 (`2`, the
problem's width) sit beside it and are charged to neither, so the sums are `21` and `24`. The suite that holds these
numbers is `tests/shape.rs`, and it is three tests: the shape's price, the same price under `bits`, and the store being
the weights and not the shape.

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
Both corpora are named above and both re-run from what is written there - the book at its address and its hash, the
source as two files of this repository at `ae33d91`. **The tree's `3.0842` is neither of them**: its corpus is the owner's
file and not in this tree, so that figure is the record of a corpus that is not here and not a number this tree re-runs.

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

```
corpus   N        arm         price    V a cell   J        the model's J   gap
book     257493   Markov u8   3.5185   0.1273     3.6458   3.2800          -0.3658
source   125711   Markov u8   3.8291   0.2606     4.0898   3.3191          -0.7707
book     257493   Markov u16  2.8736   0.2546     3.1282   3.2800          +0.1518
source   125711   Markov u16  3.0682   0.5213     3.5895   3.3191          -0.2704
```

Beside those gaps, what the saturation cost the opponent and what the narrower counter saved it:

```
corpus   price paid for saturating (u16 to u8)   bytes saved by it
book     +0.6449                                 0.1273
source   +0.7609                                 0.2606
```

The saturation costs the Markov five times and three times what the narrower counter saves it, so the gap on `J` is
arithmetic and not capability. `u16` and `u32` give exactly the same price on both corpora - the largest count is
`25376` and `51728` and neither reaches `65535` - so `u16` is the cheaper way to buy the same predictor, and the choice
between `u8` and `u16` is the choice between a different predictor and a cheaper one.

**The model is level with a first-order Markov, not ahead of it: `224` bytes level with `8` kilobytes.** The two arms
are not given the same information: the model reads the difference between each number and the target beside the
numbers themselves (`Net::features`, `src/net.rs:187`), and the Markov reads the cells before the one it makes and
nothing else. The comparison prices the two and does not show the model working the answer out on its own.

## Capacity was hidden by the rate

An earlier sweep of the units on the book, run at the rate the code shipped with, said capacity was not the problem. It
was wrong, and the rate was what hid it: at `0.00125` every doubling of the units still pays. Three seeds each, six
epochs, a window of `15` cells, on the book:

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
three seeds each, the fixed middle square as the arm to beat. **The images are the owner's files and not this tree's**,
so this table is the record of what was measured on them and not a number that re-runs here:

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
reproduced on this tree at all. The verdict stands and the gap was understated: `0.1333` rather than `0.0487`, which
is 2.7 times.
