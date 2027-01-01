# Working in this tree

The commits are the record. Each one says what it changed, what it measured and what it dropped, and a number is only a
result when the line says what it was measured on.

## The order of the arithmetic is part of the model

A refactor has to keep the order of the floating point additions, not only the algebra. The head adds a term for the
place a cell sits at, and it used to be one expression - `wpos[0] * row + wpos[1] * col` - which rounds once. Written as
a loop that adds each axis to the running value it rounds once an axis, and that last bit is not nothing: the first two
lessons come out equal to about `1e-16`, and by the thousandth window the filter's first weights are apart in the second
digit. The taught price moved from `3.7245` to `3.8671` bits a pixel, a tenth of a bit out of a rounding difference.

So a sum is accumulated in a local and added once, the order is kept, and both tasks are run before and after any change
to the model:

```
tree   3.7245 / 5.2724 / 4.7456 / 3.9660 / V 656
cats   mask IoU 0.5418, middle square 0.5905, all pixels 0.4784, V 496, work 912
line   blind 4.0393, Markov 3.0625, the model 3.7938 bits a cell
```

## Numbers

Every number is printed with the set it was measured on. An in-sample number says `in-sample` on the line itself. Every
model number is printed beside the arm it has to beat, on the same windows, with the blind arm's rates read off the
teaching rows and never off the rows being measured.

## The geometry is a shape, not a side

A window carries the extent of each axis - `[samples]` for a sound, `[side, side]` for an image, `[rows, cols, frames]`
for a film - and the bit a cell sits at is the mixed radix of that shape with the last axis fastest. A filter's length is
`pfilter(axes)`. Nothing may assume two axes.
