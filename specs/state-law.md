# The state law

**The state law** (قانون الحالة). The rule that decides whether a change to the model is worth its cells.
Any reference to it, in the log or anywhere else, uses this name.

## The objective as a function of the data

    J(N) = H·N + (k/2)·log2(N)

- `N` the positions the price was taken over,
- `H` bits a position,
- `k` the live cells.

**The price of one cell is `log2(N)/2` bits**, and it depends on `N` alone: no shape, no corpus, no
measurement. Per position that is `log2(N)/(2N)`. It **gets cheaper as the data grows** - the cell is
charged once and the text that pays for it gets longer - which is the whole reason a model is a bet on
`N`.

## The law for a change

    ΔJ = N·ΔH + (log2(N)/2)·Δk

so `J` falls exactly when

    ΔH < -(log2(N)/(2N))·Δk

**When `ΔH < 0` and `Δk > 0`** - the model reads better and holds more - the same condition is

    N/log2(N) > Δk/(2·|ΔH|)

with **`N ≥ 3`**, because `N/log2(N)` rises from its minimum at `N = e`: from three positions up, a longer
text makes every cell cheaper and the bound moves in the model's favour. Below that it does not, and the
inequality is quoted only where it holds.

**The threshold is single.** `N/log2(N) > Δk/(2·|ΔH|)` is one boundary: it rises with `Δk` and falls with
`|ΔH|`, so the verdict flips once and never comes back. There is no range of `N` where a change both pays
and does not pay.

## What share of `J` the model term is

    (k/2)·log2(N) / J

The model term is **half** of `J` when `N/log2(N) = k/(2H)`, and **under 5 per cent** when
`N/log2(N) ≈ 9.5·k/H` (exactly `9.5`, from `0.95·(k/2)·log2(N) < 0.05·H·N`).

## What bounds `J`

**There is no lower bound on `J`.** A smaller model on a longer text is always allowed to be cheaper.

What exists is a floor on the source and a ceiling on the regret:

- **the source floor**: `E[J] ≥ N·H(P)` for any prefix code, where `H(P)` is the entropy of the source -
  no model prices the text below what the text contains;
- **the regret ceiling**: `O(k·log2(N))`, the price of describing `k` free parameters at the resolution the
  text can distinguish. This is the `(k/2)·log2(N)` term and it is why a bigger model has to earn its
  cells back.

## The form proved in burhan

    n^m < m^n   for every 3 ≤ m < n

That is the monotonicity of `N/log2(N)` with no logarithm in it, which is the form `burhan` carries.

## One example, from a real run

The reference run: `N = 1,175,999`, `k = 6,780`, `H = 2.7031`, `J = 3,247,234.2` bits.

- the price of one cell is `log2(1175999)/2` = **10.083 bits**;
- the model term `(k/2)·log2(N)` = 68,360.9 bits, so its share of `J` is **2.1 per cent**.

And the commit before this file: eighty cells that nothing read were removed, `Δk = -80` with `ΔH = 0`, so
`ΔJ = 10.08275 · (-80) = -806.6` bits - exactly the gap between the two printed `J` values,
3,248,040.8 and 3,247,234.2.

## What it is not

There is a second law in this tree, **the destiny law** (قانون المصير): the cycles and tails of a
deterministic map, the thing `destiny` measures. It is a different object with a different subject. The
state law prices a change in the store against a change in the price; the destiny law describes where a
map's orbits go. They are never the same law and never the same name.

The units are the ones `specs/units.md` defines, and the `J` here is the one the binary prints.
