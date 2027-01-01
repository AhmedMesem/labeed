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
tree   held out 3.1665 bits a pixel over three seeds (3.3469 / 3.0558 / 3.0967, range 0.2911), V 512,
       against the blind arm's 4.7456; the mix on the test rows +1.4013 / +1.6158 / +1.5942
cats   mask IoU 0.5418, middle square 0.5905, all pixels 0.4784, V 496, work 912
line   the model loses to a first-order Markov on every run: 2.8736 against 3.4560 is -0.5824 bits a cell
```

## Numbers

**Every number in this file that was measured on a single seed is a mean waiting to be written.** The tree's held-out
price was `5.2724` on seed 24301, `4.5530` and `4.6703` on two others, and `3.3469` at a learning rate of `0.01` instead
of `0.05`: one seed at one rate was never a reading of the model. That was a method fault and not a wrong digit.

Every number is printed with the set it was measured on, and with the seed, the text, the set and the window on the same
line: a number that cannot be reproduced is not a number. An in-sample number says `in-sample` on the line itself. Every
model number is printed beside the arm it has to beat, on the same windows, with the blind arm's rates read off the
teaching rows and never off the rows being measured.

## The geometry is a shape, not a side

A window carries the extent of each axis - `[samples]` for a sound, `[side, side]` for an image, `[rows, cols, frames]`
for a film - and the bit a cell sits at is the mixed radix of that shape with the last axis fastest. A filter's length is
`pfilter(axes)`. Nothing may assume two axes.

## What has no coverage

`MODE=line` prints twelve numbers out of two hundred and forty lines of code and has no test of its own. A task that
measures is a task that needs a test saying the measurement is the same number twice.
