# The laws

The laws the user named, written on the architecture the model now has, with every number measured, carrying its unit and
the condition it holds under.

## The architecture the laws are written on

**The model is a transformer and a tree.** Its **weights are the memory**: what it knows is what it carries, and the store
counts those bytes. The **transformer is the policy**: given a state it names a move. The **tree is the search**: it tries
the moves the policy offers and keeps the cheapest. **`J` is the value** of a model against data, and it is the only thing
that decides.

**There are no tables in it.** A table a position is the shape the old measurements were built on, and every law written
on it is written again here or removed. The weights are a matrix and the step is an arithmetic on it - an AND and a XOR a
row for the map below, multiplication and addition and nothing else - so nothing sits outside the transformer or the tree,
and every move the tree tries carries a price.

**The price.** `J = N·H + price(model)`, with

    price(model) = 8V + L(law) + log2(M)

`N` positions, `H` bits a position, `8V` the weights in bits (`V` bytes, a byte eight bits), `L(law)` the law's own
parameters that the store does not already hold, and `M` the moves the tree chose among. **The routine is outside it**: the
text, the alphabet, the fit, the order the search walked, the loop - what two models share is not priced, and a law found
by a search that looked at more moves is not a more expensive law.

## The state law

**The law.** `J = N·H + price(model)`, and a change pays when

    ΔJ = N·ΔH + Δprice < 0,  i.e.  ΔH < -Δprice/N

When `ΔH < 0 < Δprice` that is **one threshold**, `N > Δprice/|ΔH|`: linear in `N`, crossed once, never crossed back.

**Unit.** Prices in bits, `N` in positions, `H` in bits a position. A move in the tree costs `log2(M)` bits of choice.

**Condition.** The threshold is read on two models of the same data. Where a model reproduces the data exactly, `H` is zero
for it and the whole price is the store and the choice; where it does not, the steps it misses are charged at `H`.

**What kind of statement it is.** No member of its class can violate it: "worth making" is what `J` defines, so the state
law is the definition of the value and not a claim about a model. What is falsifiable sits one step further out, and the
section below says where.

**The form proved in burhan.** `n^m < m^n` for every `3 ≤ m < n` is the monotonicity of `N/log2(N)` with no
logarithm in it, which is the form `burhan` carries. The state law no longer has an `N/log2(N)` in it - with `8V` the
threshold is linear in `N` - so that form is a fact about `N` and not a step in this law.

**Measured** (`src/bin/onelaw.rs`): the map is eight bits wide, so its weights are `8·8 = 64` bits, `8` bytes. Its orbit
from state `1` has a tail of `1` step and a cycle of `127`, so the orbit is `128` steps and, written out with no model,
`1024` bits. The search walks the map and its sixty-four single-bit flips, so `M = 65` and the choice is `log2 65 =
6.022368` bits; the price is `64 + 6.022368 = 70.022368` bits. With `H = 8` bits a step, `N* = 70.022368/8 = 8.752796`
steps: **the map pays when the orbit is longer than 8.752796 steps**, and this orbit is `128` steps, so it pays by
`953.977632` bits.

## The destiny law

**The law.** The orbit of a deterministic map has a tail `μ` and a cycle `c`. The orbit written out costs `(μ + c)·n` bits
for an `n`-bit state, the map costs `8V + log2(M)`, and the map is the cheaper description exactly when

    (μ + c)·n > 8V + log2(M),  i.e.  μ + c > (8V + log2(M))/n

**Unit.** `μ` and `c` in steps, the prices in bits, `n` in bits a state. **Condition.** The map reproduces the orbit
exactly. Where it does not, the missed steps are charged at `H` a step and the threshold moves to
`(8V + log2(M) + missed·H)/n`.

**Measured** on the same run: `μ = 1` step and `c = 127` steps, so the orbit is `128` steps and `1024` bits, against a map
priced at `70.022368` bits. The threshold is `8.752796` steps and the tail plus the cycle passes it by `119.247204` steps.

## The dimension law: off the list, and in the record with its real reason

**The name the user gave it**: قانون الأبعاد. **The numbers the run printed**: in two dimensions `ρ/λ₁` = `0.707107` for
the square lattice and `0.577350` for the hexagonal one, `k` = `2.000000` and `3.000000` there; `k` = `1.333333` for the
cubic, `2.400000` for the body-centred cubic, `2.000000` for `D4` and for the face-centred cubic. The spectral rows print
a largest reading of `0.183724`. **The ground**: `src/bin/onelaw.rs`, on the lattice each shape's cells sit on, with the
covering radius sampled on a grid and compared against the lattice's closed form.

**The reason it is not a law: it is a definition that cannot be falsified.**

- `0.707107` is `1/√2` and `0.577350` is `1/√3`. Those are the two ends of the bound, not two measurements.
- `ρ ≥ λ₁/2` by definition - a ball of radius `λ₁/2` around a lattice point holds no other lattice point - so
  `k = λ₁²/ρ² ≤ 4` for every lattice. **No member of the class can be against it.** In two dimensions the two ends are
  `1/√2` and `1/√3`, so `k` lies in `[2, 3]` and `2 + 2/d = 3` is the top end of a definition.
- **The spectral reading is a contradiction, not a confirmation.** `0.183724` against the smallest bound `2.400000` is
  `13.063048` times under it, and two numbers of one quantity cannot sit that far apart. That row measured something that
  is not `k`, and the reading is withdrawn. The `k ≤ 1` form that followed from it is wrong.

**What is not done with it**: it is not restated on the cells, and it is not measured again on the transformer and the
tree - `k` is a lattice quantity and an embedding is not a lattice. The binary keeps the rows as the record, so the next
reader does not rebuild it.

## How a retraction is classified

Every withdrawn result is written as one of three, because the three come back differently:

- **empty** (فاضية): no member of its class can violate it. It does not come back.
- **contradictory** (متناقضة): the measurement and the bound are on two different quantities. It comes back when the
  quantity is defined right.
- **suspended on a ground** (معلّقة على أرضية): the ground changed and nothing else did. It comes back with one run on the
  new ground.

The dimension law is empty on the lattice reading and contradictory on the spectral one. It is off the list.

## The fewest-variables law

**The law.** A variable is a row of the weights, a row is bits in the store, so at equal `H` the model with fewer rows wins
at every `N`: the store is the whole of the difference and a row has to earn itself back through the data. The condition is
the state law's threshold with `Δprice` the row's bits.

**Measured**: the store is `64` bits at `n = 8` and the choice `6.022368` bits; at equal `H` the store is the whole
difference between two models, the same at every step.

## The price rule, measured

The same family of `65` maps, searched in ascending order and in descending order: both perform `65` fits, both find the
same map, and both price it at `70.022368` bits. **The same map found by two searches prices the same**, and the routine's
fits and their order are in neither price.

## Is each law falsifiable?

The test, applied to each: **is there a member of the law's class that could be against it?** A law with no such member is
a definition, and it is named as one here rather than left to look like a claim.

- **The state law**: no member of its class can violate it, because "worth making" is what `J` defines. It is the
  definition of the value. Its falsifiable content is one step out: **that a change which lowers `J` on the grounds it was
  priced on generalizes to a ground it was not priced on.** The gate prices two grounds (`G_data` and `G_ask`). The third
  ground is now run, below, and **the claim did not hold on it**.
- **The fewest-variables law**: the same answer, and the other half of the same definition. At equal `H` the store
  decides, and no member of the class can be against it.
- **The destiny law**: yes, there is one. A description of the orbit cheaper than the map - a smaller map with the same
  orbit, or a program that prints it - is a member of its class that breaks the claim. The law names the condition under
  which the claim stands, and it is the only one of the four that carries a falsifiable claim today.

## The third ground

The one claim the state law makes about the world is that a change which lowers `J` on the grounds it was priced on
generalizes to a ground it was not priced on. `src/bin/third.rs` prices that claim.

**The grounds, defined.** `G_data` is the first half of source 1's orbit - a law `A` and a source offset `b1`. `G_ask` is
the second half of the same orbit. **`G_third` is the orbit of the same law `A` under a different source offset `b2`**: the
law is shared and the offset is the source's, and that is the shift the ground tests. The control is a third ground from
the same source as `G_data` - same law, same offset, a different start - so a flip can be attributed to the shift and not
to the price.

**The arms** differ by exactly that parameter: the linear arm is `x -> A·x`, `n*n = 64` bits; the affine arm is
`x -> A·x + b`, `n*n + n = 72` bits, with `b` fitted on `G_data`. The law `A` is the same in both.

**The numbers**, at `n = 8` bits, `b1 = 00000111`, `b2 = 00000001`, and 128 steps an orbit. The fit recovers
`b = 00000111`, which is source 1's offset.

- the linear arm: `H` = `3.000000` bits a step on `G_data`, `3.000000` on `G_ask`, `1.000000` on `G_third`, `3.000000` on
  the control; `J` = `257.000000`, `254.000000`, `193.000000`, `449.000000` bits.
- the affine arm: `H` = `0.000000`, `0.000000`, `2.000000`, `0.000000`; `J` = `73.000000`, `73.000000`, `329.000000`,
  `73.000000` bits.
- **the counts, and why the numbers are not `64 * H + weights`.** The grounds are not the same length: `G_data` is `64`
  positions, `G_ask` `63`, `G_third` `128`, the control `128`. `J = positions * H + weights + log2(M)`, with `M = 2` arms
  so the choice costs `1` bit: `63 * 3 + 64 + 1 = 254` on `G_ask`, and a reader who multiplies by `64` gets `257` and
  concludes the number is wrong.
- **the verdict**: `J` picks the affine arm on `G_data` and on `G_ask`, and **the linear arm on `G_third`**. The choice
  does not carry.
- **the control**: on a third ground from the same source `J` still picks the affine arm, so the shift and not the price
  is what moved the choice.

**What it means.** The offset belongs to the source and not to the law, and it is exactly what `J` bought on the two
grounds it was priced on: 73 bits against 257, because it explains three bits a step on the source it was fitted to. On the
ground where those three bits are not there, the same parameter costs two bits a step and the arm loses. **So the state
law's generalization claim is not established**: it failed on the first ground that shifted a parameter the law does not
own.

**What it does not prove.** One synthetic ground, one shift, one pair of arms. A ground that shifts something else - the
alphabet, the source's law rather than its offset, the length of the text - may carry the choice. The claim is "not
established", not "false in general", and the ground is named here so the run can be repeated with another shift.

## What the new architecture removed

- **The count-table plant and its two shapes** - the table a position, one class and two - and the threshold measured on
  them. They were built on counting, so they are gone rather than rewritten; the threshold they measured (`52.071324`
  positions, first integer `53`) is not quoted anywhere now.
- **The class key's cells and the store a table costs.** Counting again, and gone.
- **The dimension law**, deleted with its record kept.
- **`J = H·N + 8V` as the whole of `J`.** The model term is now `price(model)`, with the law's parameters and the choice
  inside it; the store is one of its three terms.

## What is not measured yet

**`H` for a transformer and a tree on a text.** No model of that shape is in this tree yet - the search and attention
binaries are in a pending move - so the only `H` printed here is the exact-orbit case, where a map reproduces its data and
`H` is zero for it. The number the state law needs for a text is the bits a position the policy and the search together
achieve on it, measured on a held-out half, and until that run exists this paper says so instead of quoting one.

## Where the numbers come from

`cargo run --release --bin onelaw` and `cargo run --release --bin third`, the lines they print, and `tests/laws.rs` and
`tests/third.rs`, which hold every claim above against those prints: the lattice record and its two bounds, the two searches pricing one map the same, the price as store and choice, the
threshold as `price/H`, the tail and the cycle, and the same threshold arithmetic on sixty-four drawn pairs.
