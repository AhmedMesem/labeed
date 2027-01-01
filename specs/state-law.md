# The state law

**The state law** (قانون الحالة). The rule that decides whether a change to the model is worth its cells.
Any reference to it, in the log or anywhere else, uses this name.

## The objective as a function of the data

    J(N) = H·N + 8·V

- `N` the positions the price was taken over,
- `H` bits a position,
- `V` the store in bytes.

**The price of one byte is 8 bits**, and it is the width of the byte and not a choice: the store is a file
and a file is counted in bytes. Per position that is `8V/N`. It **gets cheaper as the data grows** - the
store is paid once and the text that pays for it gets longer - which is the whole reason a model is a bet
on `N`. What does not depend on `N` is the absolute term: `8V` bits, whatever the text.

The capacity estimate `(k/2)·log2(N)` is the other reading of the same model term, and the run prints it
beside `J` as `J bic` with its own arithmetic. It is a comparison and not a definition: `J` is what the
store costs, and the store costs its bytes.

## The law for a change

    ΔJ = N·ΔH + 8·ΔV

so `J` falls exactly when

    ΔH < -(8/N)·ΔV

**When `ΔH < 0` and `ΔV > 0`** - the model reads better and holds more - the same condition is

    N > 8·ΔV/|ΔH|

**The threshold is single.** `N > 8·ΔV/|ΔH|` is one boundary: it rises with `ΔV` and falls with `|ΔH|`, so
the verdict flips once and never comes back. There is no range of `N` where a change both pays and does
not pay, and no minimum on `N`: the threshold is linear in `N`, where the old form had `N/log2(N)` in it
and a floor of three positions under that.

## What share of `J` the model term is

    8·V / J

The model term is **half** of `J` when `N = 8V/H`, and **under 5 per cent** when `N > 152·V/H` (the
`152` is `19·8`: from `0.95·8V < 0.05·H·N`, which divides to `N > 19·8V/H`). On the reference run, `V` is
54,240 bytes and `H` is 2.7938, so half is at 155,318 positions and five per cent at 2,950,990 - and the
reference `N` of 1,175,999 sits between them, at **11.7 per cent**.

## What bounds `J`

**There is no lower bound on `J`.** A smaller model on a longer text is always allowed to be cheaper.

What exists is a floor on the source and a ceiling on the regret:

- **the source floor**: `E[J] ≥ N·H(P)` for any prefix code, where `H(P)` is the entropy of the source -
  no model prices the text below what the text contains;
- **the regret ceiling**: `8V`, the price of the store the model keeps. This is the second term of `J` and it
  is why a bigger model has to earn its bytes back.

## The form proved in burhan

    n^m < m^n   for every 3 ≤ m < n

That is the monotonicity of `N/log2(N)` with no logarithm in it, which is the form `burhan` carries. The
state law no longer has an `N/log2(N)` in it: with `8V` the threshold is linear in `N`, so this form is a
fact about `N` and not a step in this law.

## One example, from a real run

The reference run: `N = 1,175,999`, `k = 6,780`, `V = 54,240` bytes, `H = 2.793756627` bits a position, `J = 3,719,375.0` bits, and `J = N·H + 8·V` = `3,285,455 + 433,920`. `H` is written to nine places because the four the binary prints put `N·H` `51` bits above `J`: `2.793756627` is `3,285,455 / 1,175,999`, the run's own `J` minus the store over its positions, so a reader can multiply the line out by hand.

- the store is `8·54,240` = **433,920 bits**, which is `433,920/1,175,999` = **0.3689 bits a position**;
- its share of `J` is **11.7 per cent**. The capacity estimate the run prints beside it, `J bic`, charges
  `(k/2)·log2(N)` = 68,360.9 bits, **1.8 per cent**.

**One byte is worth `8/N` of a position**: at this `N`, `8/1,175,999` = 6.80·10⁻⁶ bits a position. A change
that adds a byte has to take at least that much off `H` to pay for itself; a change that removes one may
cost that much and still pay.

## What it is not

There is a second law in this tree, **the destiny law** (قانون المصير): the cycles and tails of a
deterministic map, the thing `destiny` measures. It is a different object with a different subject. The
state law prices a change in the store against a change in the price; the destiny law describes where a
map's orbits go. They are never the same law and never the same name.

The units are the ones `specs/units.md` defines, and the `J` here is the one the binary prints.
