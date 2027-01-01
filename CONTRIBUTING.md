# Working in this tree

The commits are the record. Each one says what it changed, what it measured and what it dropped, and a number is only a
result when the line says what it was measured on.

## The order of the arithmetic is part of the model

A refactor has to keep the order of the floating point additions, not only the algebra. The head adds a term for the
place a cell sits at, and it used to be one expression - `wpos[0] * row + wpos[1] * col` - which rounds once. Written as
a loop that adds each axis to the running value it rounds once an axis, and that last bit is not nothing: the first two
lessons come out equal to about `1e-16`, and by the thousandth window the filter's first weights are apart in the second
digit. The taught price moved from `3.7245` to `3.8671` bits a pixel - `0.1426` bits, 14% of a bit, out of a rounding
difference.

So a sum is accumulated in a local and added once, the order is kept, and both tasks are run before and after any change
to the model:

```
tree   held out 3.1665 bits a pixel over three seeds at `RATE=0.01` (3.3469 / 3.0558 / 3.0967, range 0.2911), V 512,
       against the blind arm's 4.7456; the mix on the test rows +1.4013 / +1.6158 / +1.5942
cats   mask IoU 0.5418, middle square 0.5905, all pixels 0.4784, V 496, work 912
line   level with a first-order Markov, not ahead of it: 224 bytes level with 8 kilobytes, see "The opponent's bytes"
```

## Numbers

**Every number in this file that was measured on a single seed is a mean waiting to be written.** The tree's held-out
price was `5.2724` on seed 24301, `4.5530` and `4.6703` on two others, and `3.3469` at a learning rate of `0.01` instead
of `0.05`: one seed at one rate was never a reading of the model. That was a method fault and not a wrong digit.

Every number is printed with the set it was measured on, and with the seed, the text, the set, the window and the rate
on the same line: a number that cannot be reproduced is not a number. An in-sample number says `in-sample` on the line itself. Every
model number is printed beside the arm it has to beat, on the same windows, with the blind arm's rates read off the
teaching rows and never off the rows being measured.

## The geometry is a shape, not a side

A window carries the extent of each axis - `[samples]` for a sound, `[side, side]` for an image, `[rows, cols, frames]`
for a film - and the bit a cell sits at is the mixed radix of that shape with the last axis fastest. A filter's length is
`pfilter(axes)`. Nothing may assume two axes.

## The rate is not a detail

The learning rate a task ships with is a measured quantity, not a default. On the one-axis task over *Pride and
Prejudice*, three seeds each, six epochs, eight units:

```
rate     price    range    J        against the 8-bit Markov's J of 3.6458   against the 16-bit one of 3.1282
0.05     4.1545   0.7156   4.1615   +0.5157                                  +1.0333
0.01     3.4560   0.1089   3.4629   -0.1829                                  +0.3347
0.005    3.2776   0.0266   3.2845   -0.3613                                  +0.1563
0.0025   3.2873   0.0585   3.2943   -0.3515                                  +0.1661
0.00125  3.2731   0.0381   3.2800   -0.3658                                  +0.1518
```

`0.005` is the bottom **on this corpus**: below it the price stops falling and the range stops narrowing. The same sweep
on this repository's own source has not bottomed at `0.00125`: there the model's `J` is `3.3191` against the 8-bit
Markov's `4.0898` and the 16-bit one's `3.5895`, so it is ahead of the opponent on `J` while the price itself is still
falling with the rate. Both corpora are in the section below.

So the rate the code shipped with is ten times the bottom on the book, and on the tree the difference between `0.05` and
`0.01` was `1.66` bits a pixel (`4.8319` against `3.1665`). Every number in this file measured at `0.05` is a number
measured at a rate that was too big, and is worth re-measuring.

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

**The model is level with a first-order Markov, not ahead of it: `224` bytes level with `8` kilobytes.**
