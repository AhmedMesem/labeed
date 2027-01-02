# The laws

Three laws decide everything in this tree, and each one is arithmetic a test can call. `src/lib.rs` is where
they are functions; this file is where they are stated, with what each one prices.

## The state law

`J = N·H + 8·V + log2(M)`, in bits, and a change pays when

    ΔJ = N·ΔH + 8·ΔV + Δlog2(M) < 0,  i.e.  N > 8·ΔV/|ΔH|

`N` positions, `H` bits a position, `V` the store in bytes at eight bits each, `M` the states the read chose
among. The store's term is `8·V` by default and the code length of `src/code.rs` when a run asks for it
(`STORE_PRICE=coded`): a store written in fewer bits is worth fewer, and one whose code is dearer than its
bytes is still charged its bytes. One byte is worth `8/N` of a position: at `N = 10872` that is `0.0007358352` bits a position, which
is the `one byte` field on the `PRICE` line. A row of the map has to buy that much to earn its place.

It prices the whole tree: a weight, a row of a fact table, a rank-`r` adapter and a byte of a code are all
`8·ΔV` against the `N·ΔH` they buy. It is the definition of the value, so no model of its class can be
against it, and every other law here is a consequence of it rather than a second judge.

## The destiny law

The orbit of a deterministic map has a tail `μ` and a cycle `c`. The orbit written out costs `(μ + c)·n` bits
for an `n`-bit state; the map costs `8V + log2(M)`; the map is the cheaper description exactly when the orbit
is dearer.

It prices the depth: `(8V + log2 M)/n` is how many applications a store can afford before writing the states
out is cheaper than the map that produces them, and that division is where the chain's depth comes from. It
is the one falsifiable claim in this tree: a smaller map with the same orbit, or a program that prints the
orbit, would break it.

## The fewest-variables law

A variable is a row of the map and a row is bits in the store, so at equal `H` the model with fewer rows wins
at every `N`. Depth is not a row: the chain applies one map `T` times and the read chooses among `T + 1`
states, which costs `log2(T + 1)` bits and not another layer.

It prices a shape: two models that read the same text at the same `H` are not the same price, and the one
with fewer rows is cheaper before any text is read at all.

## The fourth name is not here

The dimensions law was withdrawn from this tree. `ρ ≥ λ₁/2` holds by definition, so no lattice can be
against `k ≤ 4`, and the spectral reading that seemed to confirm it sat `13.06` times under the bound, which
is a contradiction and not a measurement. A law no member of its class can be against is a definition, and
the definitions that price anything here are the three above.

## What was removed, and the number that removed it

A negative belongs here and not in the code. These were measured, lost, and are gone from the tree; the line
stays so the same idea does not come back without meeting the same number.

- **The natural gradient and its Fisher metric** (`src/geom.rs`, `src/bin/geom.rs`, `src/bin/geometry.rs`,
  `latent::train_natural`, and the `METRIC` switch that only fed them) - removed in #660. The step was
  `-eta·g/(sqrt(F) + eps)` with `F` the batch's own second moment. Over five seeds at the same budget it read
  `0.890` on held-out text against `0.878` for the plain step, and its best run (`0.751657`, `J` 122569.35) was
  beaten on the mean by a plain walk that needed nothing stored. The metric was 82944 bytes of state that could
  not go in `V`: a store that is not in the store is not a store.

- **A store priced from a parameter count** - removed in #656, #657, #658. `V` was `weights + scales`, a number
  derived from the shape. It is now the length of the shipped container: the payload, the store's header, and
  the container's own header, all of them counted because all of them are on disk. The arithmetic is the same
  and the argument is not.

## What a store is made of

Two measurements, so nobody derives them again.

- **Weights do not compress under a matcher.** LZ77 over the int8 store's 120870 bytes gives 121827 - a ratio of
  1.0079, longer than the file, because trained weights have no repeated substrings. That is not a null about
  compression; it is a statement that this is the wrong coder for this store.
- **Weights do compress under an entropy coder.** The same store's byte histogram has 252 distinct values and
  6.7996 bits a byte, an order-0 ceiling of 102734 bytes (0.85 of the file), and an order-0 Huffman code of
  104064 bytes, which is 16806 bytes and 134448 bits off `8V`. That was the byte-a-weight store; the companded
  six-bit store that replaced it (#668) reads 5.1700 bits a byte over 166 distinct values and 79749 packed.
  Heavy-tailed weights are skewed, not random, and a compander makes them more so.
- **Facts compress under a dictionary.** The fact table's flat store is 10490 bytes and its coded form 6214: a
  fact base is a different kind of store from a weight store, with a different price per byte, and `V` should
  be read with that in mind.

- **The checkpoint is not the store.** `memory.bin` is the working file: every weight as an `f64` and the
  optimiser's two moments, most of it not weights at all. It is scratch, it is never shipped, and it is never
  in `V`.

## The bounds framework, and what in it is measured

`J` is not a definition. It is an achievable code length, and it sits between two computable numbers. Each line
below is the formula, where it is stated, and the artifact the number came from - or the word that says no
number exists yet.

1. **The upper bound.** `J = N·H + 8·V + log2(M)` is a code that exists and is paid for: a model written down,
   and a text read against it. `LAWS.md:8`, `src/lib.rs:95` (`objective`). Measured on every `PRICE` line, e.g.
   `codelen` on `corpus/ckpt-a.txt`, on the companded store that became the default in #668 and on the one basis
   of #670: `STORE|transformer|price flat|H 0.381986|N 799744|V flat 79795 bytes|8V flat 638360.0000|J flat
   943859.2012`.

2. **The lower bound.** `J_floor(b) = N·(H0 + dH_floor(b)) + 8·V(b)`, with
   `dH_floor(b) = sigma^2·2^(-2b)·2·pi·e·G` and `G = 1/12` for the cubic cell a per-tensor uniform scale is.
   `src/bin/grainfloor.rs`, the `GRAIN` line's `floor` column and the module page. Measured on
   `corpus/ckpt-a.txt`: floor `0.000000042242` at eight bits against the store's `0.000000223347`.

3. **`J >= J_floor`, and the gap is quantiser efficiency.** `src/bin/grainfloor.rs`, the `efficiency` column.
   Measured: measured over floor is `5.2873, 5.3266, 5.8926, 10.2768` at 8, 6, 4 and 2 bits - 1.20 to 1.68 bits a
   weight of headroom. The `J` form of the same ratio reads 1.0000 to 1.0112 because `8V` dominates `J` and the
   floor models only the distortion penalty on `H`, so the distortion ratio is the informative one.

4. **The quantiser and the entropy coder compete for the same redundancy, and it cannot be collected twice.**
   `src/bin/perchannel.rs`, the `BLOCK` lines. Measured (#665) on the byte-a-weight store: per-channel scaling
   moved it from `104064` to `118706` packed bytes *while halving distortion* - `5.2873` to `2.1552` - because a
   per-tensor scale leaves the byte histogram skewed and a finer scale flattens it, so Huffman hands back what
   the quantiser saved. This is the law that closes the grain question: a saving that shows up in distortion and not
   in the packed length is not a saving.

5. **The compander costs no bytes; a codebook costs `2^b` floats a tensor.** `src/bin/perchannel.rs:132`
   (`compand`), whose map is analytic and known to both ends. Measured for the compander (zero bytes, and the
   six-bit store lands at `79795` of `V` against the byte store's `104110`); **stated-not-measured** for the
   Lloyd-Max codebook -
   no codebook path is written in this tree, so its price is arithmetic and not a file.

6. **The symmetry law.** `L(G-invariant description) = L(free description) - log2|G|`; the hexagonal case gives
   `|G| = 6`, so `2.58` bits. **Stated-not-measured.** Nothing in this tree constructs a `G`-invariant description
   or a hexagonal cell, so the number is the formula's and no run produced it.

7. **The selection term.** `log2(M)`, one choice among `M` states. `src/lib.rs:95` (`objective`), pinned by
   `tests/laws.rs`. Measured where the term was wrong: #652 charged `M` instead of `log2(M)` in five lines and
   every `J` moved `14.7521` bits, which is `19 - log2(19)` at depth 18.

8. **The crossover.** `N* = 8·dV/dH`: the text length at which a bigger store's better `H` pays for its bytes.
   `src/lib.rs:103` (`threshold`), printed by `compare`'s `THRESHOLD` line. Measured on `corpus/held.txt`
   (`LOAD=corpus/ckpt-a.txt`):
   `THRESHOLD|dV 79506 bytes|dH 0.548582 bits a bit|N pays 1159440|positions`.

Two of the eight are stated and not measured, and they are marked so rather than sitting in the list as if a run
had produced them. A law whose number has no artifact is a claim; the difference matters more here than anywhere,
because this section is what someone would check the tree against.

## 2027-01-02: description length, domain transfer and encoding

Laws from one day of work on description length, domain transfer and encoding. English, for merging
into LAWS.md.

**Where the artifacts are.** Every entry names the file that produced its number. Those files are from the
project this section came from and are **not in this repository** - `nodes.py`, `energy.py`, `factor.py`,
`unrolled.py`, `rnn.py` and the rest are named so the number can be traced, not because a checkout of this tree
can reproduce it. Nothing here was produced by a binary in `src/bin`; the figures in the sections above are.

**Status legend.** MEASURED means an artifact produced the number and the artifact is named in the
entry. STATED means the claim has no artifact from this work; it is recorded because it was asserted
and may be useful, and it must not be read as a measurement. DERIVED means it follows from the stated
cost model rather than from data.

**The law under all of them (L19).** Every number below travels with its encoding. Four separate
encoding decisions changed an answer in one day: the distortion ratio, the gzip V proxy, the
factor-count key, and the primitive set. Where a number depends on a convention, the convention is
named in the same line.

**J, used throughout.** J = N·H + 8·V + log2(M), as LAWS.md line 1 states it, priced by a local
implementation in every case below; no repo binary was used or available.

---

### L1. Entropy and bits are one quantity up to k_B ln 2, and there are two distinct W

- **Statement.** Description entropy and value entropy are different quantities. A description is a
  string, and its entropy is the number of bits in it. A value is an element of a set, and its entropy
  is the log of the size of that set. For any expression, bits_description >= bits_value. The energy
  language measures the second, so an energy figure is a floor on the cost of an expression, never
  the cost itself.
- **Formula.** bits = S / (k_B ln 2). bits_description(expr) = nodes(expr) · log2(11).
  bits_value(expr) = log2(energy(expr)), with energy(variable) = 7, energy(A·B) = energy(A)·energy(B),
  energy(A+B) = energy(A)+energy(B).
- **Artifact.** `nodes.py` counts tree nodes over the alphabet {x, y, +, ×, 0..6}; `energy.py` computes
  energy and its log.
- **Measured.** x³+y³: description 11 nodes × 3.459 = 38.05 bits; value log2(686) = 9.42 bits. The
  inequality holds with a ratio of 4.04.
- **Holds under.** Expressions over F_7 written with + and × only.
- **Status.** The inequality is MEASURED on this witness. The k_B ln 2 identity is STATED: no
  thermodynamic measurement was made.
- **Overlaps.** The joules work above converts *energy* with `bits · k·T·ln2`; this entry converts *entropy*
  in `J/K` with `S / (k_B·ln 2)`, which carries no temperature. The same constant applied to two different
  quantities - neither corrects the other, and the STATED status here is not lifted by that section.

### L2. Multiplication accumulates bits, addition costs at most one

- **Statement.** Because a product multiplies energies, its bit cost is the sum of its factors' costs.
  Because a sum adds energies, its bit cost is at most max + 1. So the cheapest form of an expression
  is the one with the fewest multiplications, and any factoring adds multiplications.
- **Formula.** bits(A·B) = bits(A) + bits(B); bits(A+B) = log2(2^bits(A) + 2^bits(B)) <= max + 1.
- **Artifact.** `energy.py`.
- **Measured.** x³ = 3 × 2.807 = 8.42 bits. x³+y³ = log2(686) = 9.42 bits, exactly +1.00 bit for the
  sum (log2(686/343) = 1.000).
- **Holds under.** The energy rule as stated in L1.
- **Status.** MEASURED.

### L3. The sum-of-powers identity is cheaper expanded under all four cost languages

- **Statement.** x^k + y^k costs fewer bits expanded than factored, under every encoding tried:
  monomial tokens, the norm primitive, tree node count, and energy.
- **Formula.** The four costs are defined in `arith.py` (E = 2.807, M = 3.322, F = 1.585 bits),
  `norm.py` (adds N = 1.585 bits for the norm symbol), `nodes.py` (3.459 bits per node), `energy.py`
  (bits = log2 energy).
- **Measured.** x³+y³: monomial-token 12.26 expanded against 41.53 factored, 21.04 with the norm
  primitive; node-count 38.05 against 51.89; energy 9.42 against 11.42 (constants free) or 15.42
  (constants at energy 7). Four of four languages, and the same verdict for all six k from 1 to 6.
- **Holds under.** F_7, degree <= 3, the stated primitive sets.
- **Status.** MEASURED. This is the strongest claim in the day's work because it does not depend on
  which encoding was chosen.

### L4. Factor count equals the number of MITM joins on the identity

- **Statement.** The number of projective solutions of x^k + y^k = 0 over a field equals the number of
  linear factors of x^k + y^k. The factorization is the solution set of the identity, so a
  meet-in-the-middle search joined on the identity recovers it.
- **Formula.** matches(k) = |{(x:y) in P^1(F_7) : x^k + y^k = 0}| = number of linear factors.
- **Artifact.** `arith.py`: `join_count(k)` enumerates projective solutions; `factor_list` factors.
- **Measured.** k = 1..6 gives matches 1, 0, 3, 0, 1, 0 and linear factors 1, 0, 3, 0, 1, 0. Equal for
  every k, including the cases where nothing splits.
- **Holds under.** F_7, where cube roots of unity exist (2 and 4, since 2³ = 4³ = 1).
- **Status.** MEASURED for k = 1..6.

### L5. Factor count is not a description length unless the factors are named

- **Statement.** Counting irreducible factors without naming them does not identify a function, so it
  cannot be a code. A count that is cheaper than log2(number of functions) is provably not injective.
- **Formula.** cost = deg + r, where r is the irreducible factor count; compare with log2(256) = 8.
- **Artifact.** `factor.py`; `results/func_cost.json`.
- **Measured.** Only 8 distinct (degree, factor-count) descriptions exist for the 256 functions of
  (a,b,s), and the largest class holds 96 functions sharing one description. The mean cost under this
  key is 3.7 bits, below the 8 bits needed to distinguish 256 objects.
- **Holds under.** Boolean functions of three variables, priced per L1 of this document.
- **Status.** MEASURED. Charging the factor identity instead (3 bits per monomial of each factor) gives
  a mean of 26.0 bits against 25.1 for the monomial form, so factoring is not cheaper once the
  identity is paid for.

### L6. A boolean ANF is multilinear, so no power identity can appear in it

- **Statement.** Every ANF is multilinear: no variable appears with exponent above 1. So x³ cannot
  occur in any boolean description, and no search over boolean programs can find a cube identity.
  Consequently the irreducible factor counts over F_2 and over F_4 are identical.
- **Formula.** deg_v(ANF) <= 1 for every variable v.
- **Artifact.** `factor.py` (Möbius transform to ANF, multivariate division, factor counting).
- **Measured.** Over F_2: 2 functions with no factors, 198 with one, 48 with two, 8 with three. Over
  F_4 identical, zero differences on all 256.
- **Holds under.** Boolean functions of (a,b,s).
- **Status.** Counts MEASURED. The reason is DERIVED: if a multilinear F_2 polynomial had an
  F_4-linear factor not defined over F_2, its Frobenius conjugate would divide it too, and the product
  would carry a squared variable, which a multilinear polynomial cannot have.

### L7–L8. Word factorization, and why the folded space cannot falsify the fewest-variables claim

*(These two items are merged: they are properties of one space and the second is a consequence of the
first's cost model.)*

- **Statement.** In a space of k-position programs over a fixed alphabet, a program whose word has
  period p can be written once plus a repeat count instead of k times. The saving is exactly
  3(k−p) − ceil(log2(k/p)) bits at 3 bits per transition. This is the free-monoid analogue of a
  factored form: a power is cheaper written as a power. It is not the algebraic identity. In that same
  space the folded cost is strictly increasing in p and the variable count equals p, so fewest
  variables and fewest bits are the same objective by construction, and the space cannot falsify the
  claim that the fewest-variable formulation wins.
- **Formula.** folded(p) = 3p + ceil(log2(k/p)) + 1; expanded = 3k + 1; saving = 3(k−p) − ceil(log2(k/p)).
- **Artifact.** `unrolled.py` (8-kind alphabet: carry, borrow, no-state, and, or, hold, flip,
  constant-zero; MITM joined on the middle state s4), `mixed.py`; `results/U.json`, `U_synth.json`,
  `M.json`.
- **Measured.** k=8: p=1 gives 7 bits against 25 expanded, saving 18 bits, exact on 8,000 held-out
  examples; p=2 saves 16; p=4 saves 11; p=8 saves 0. Every program verified exact on held-out data.
- **Holds under.** The 8-kind alphabet; the stated costs. nand, nor and mult have no exact program in
  that alphabet.
- **Status.** Savings MEASURED. The "cannot falsify" conclusion is DERIVED from the cost model.

### L9. Transfer: the same rule costs zero parameters, a new parameter is free, a new rule is graded

- **Statement.** Transfer is a number of bits. A target whose rule is the same rule at a different
  width costs no new parameters. A target that adds a parameter to the same structure is free as well.
  A target with a new rule costs new parameters, and the amount is graded by structural distance. The
  operational definition of "a new rule" is a target whose cheapest add-on costs at least as much as a
  fresh law.
- **Formula.** J = N·H + 8·V + log2(M); ΔJ = J(target | source) − J(target from scratch).
- **Artifact.** `rnn.py` (recurrent bit-algorithm learner), `run.py`; `results/T.jsonl`, `A.jsonl`.
- **Measured.** add mod 2^9 and 2^10: zero new parameters, J = 3.4 bits against 10,002.2 from scratch,
  ΔJ = −9,998.8. xor: rank-1 add-on, 64 parameters, 516.9 bits, ΔJ = −9,484.4. sub mod 2^8: rank-8
  add-on, 512 parameters, 4,678.4 bits, ΔJ = −5,323.6. mult mod 2^8: no add-on up to 2,048 parameters
  reaches exactness, and the best one costs 127,386.8 against 36,617.9 for a fresh law, ΔJ = +90,768.9.
  The line between "new parameter" and "new rule" sits between 4,096 and 16,384 bits of add-on, that is
  between one third and 1.3 times the base model's own 10,000 bits.
- **Holds under.** N = 64,000 held-out output bits, V = 1,250 base model, 4 seeds per condition.
- **Status.** MEASURED.

### L10. Full fine-tuning buys almost nothing, because J charges every parameter again

- **Statement.** Transfer appears in J only when the second domain can be written as a small edit.
  Full fine-tuning re-specifies the trunk, so it pays the full parameter cost a second time and cannot
  beat training from scratch by more than a bit or so on an exactly-solved domain.
- **Formula.** J = N·H + 8·V + log2(M) charges 8 bits per parameter on every description.
- **Artifact.** `results/T.jsonl`.
- **Measured.** Fine-tuning against scratch: add mod 2^9 gains 1.2 bits, add mod 2^10 gains 0.8, xor
  gains 0.0, sub loses 10.0. **Correction to the figure of 11 bits:** mult mod 2^8, which is not solved
  exactly, gains 575.3 bits from fine-tuning. The "never more than 11 bits" form of this law holds only
  for the exactly-solved domains; where both models are far from exact the data term dominates and
  fine-tuning helps a great deal.
- **Holds under.** The conditions in L9.
- **Status.** MEASURED, and the law as previously stated is corrected here.

### L11. Rule level and network level are different measurements

- **Statement.** A rule written as a program costs two to three orders of magnitude fewer bits than a
  network that computes the same function on the same data. J applied to networks therefore measures
  the network, not the rule, and a transfer number computed on networks is a statement about
  parameters, not about bits of rule.
- **Formula.** Program cost = 3 bits of length + 3 bits per monomial, plus 1 bit for the initial state.
- **Artifact.** `grammar.py` (exhaustive search of 131,072 one-bit-state programs); `results/G.json`.
- **Measured.** Programs recovered exactly: and 10 bits, xor 13, add 25, sub 31. The trained network on
  the same held-out data costs J = 10,003 bits.
- **Holds under.** Closed domains with exactly statable rules; one-bit state machines over (a,b).
- **Status.** MEASURED.

### L12. J has no encoder term, so a re-encoding is scored as free transfer (open decision)

- **Statement.** J = N·H + 8·V + log2(M) has no term for the encoder or the architecture, so a change
  of representation with no new parameters scores the same as no change at all. This is an open
  decision, not a law: either J gains an encoder term or the framework cannot distinguish "the same
  rule" from "a different rule that happens to be a re-encoding".
- **Formula.** subtraction's add-on is a re-encoding (negate the second operand, inject carry-in 1) and
  costs V = 0.
- **Artifact.** `classify.py`; `results/C.jsonl`.
- **Measured.** sub mod 2^8 by re-encoding: 3.8 bits. Identity transfer on add mod 2^9: 3.4 bits. The
  difference, 0.4 bits, is data code, not encoder code.
- **Holds under.** As in L9.
- **Status.** MEASURED as a fact about J; the resolution is an OPEN DECISION.
- **Overlaps.** The state law at the head of this file is the same `J`, and it has no encoder term either, so
  the open decision is about that law as well as about the one measured here. The line above is not edited.

### L13. Prior break-even is prior cost divided by per-domain saving

- **Statement.** A prior that reorders a search pays for itself after (cost of describing the prior) /
  (bits saved per domain) domains. Below that count, a worse J than from-scratch is the expected
  result, not a failure.
- **Formula.** break-even = prior_bits / mean_saving_bits_per_domain.
- **Artifact.** `loop.py`, `analyse.py`; `results/L.json`.
- **Measured.** Similarity-first prior, 48 bits, saving 6.33 bits/domain: break-even 7.6 domains.
  Generalisation only (excluding identical-program recurrence), 19.2 bits saved against a 48-bit prior:
  break-even about 20 domains. With the three seed rules charged as well, 96 bits against 7.38
  bits/domain: break-even 13.0 domains, just past the end of the 12-domain sequence.
- **Holds under.** The 12-domain sequence and 3-seed prior of `loop.py`; the stated pricing.
- **Status.** MEASURED.

### L14. Recognition dominates, near transfer is small, unrelated transfer is zero

- **Statement.** In a stream of domains, most of the saving from a learned prior is identical-program
  recurrence, which is recognition and not generalisation. Near transfer contributes a small amount.
  Unrelated domains save nothing and cost about what the whole space costs.
- **Formula.** saving = log2(candidates under the fixed order) − log2(candidates under the prior).
- **Artifact.** `stream.py`, `orders.py`; `results/S_stream.json`, `O.json`.
- **Measured.** Of 75.9 bits saved over 12 domains: 56.8 from identical-program recurrence over 4
  domains, 18.5 from near transfer over 7 domains, 0.6 from a novel program. Unrelated domains cost
  15.6 bits per domain (mean log2 of candidates, 14 domains, `S_stream.json`) against a 17-bit ceiling
  for the entire 131,072-program space; the replay in `O.json` gives 15.1 for the same class.
- **Holds under.** Three stated mixes, 15 domains each, last 5 of each held out.
- **Status.** MEASURED.

### L15. Similarity-first is the usable search order; variable count is not

- **Statement.** Ordering candidates by agreement with rules already found beats ordering by variable
  count and beats ordering by bit cost. Variable count is not a usable key because almost the whole
  space shares one value of it.
- **Formula.** candidates examined = rank of the first exact program under the ordering.
- **Artifact.** `orders.py`; `results/O.json`.
- **Measured.** Over 45 domains, sum of log2(candidates): similarity-first 385.8 bits, variable-first
  613.4, cost-first 599.0. The variable key puts 130,560 of 131,072 programs (99.6%) in a single
  vars=3 block, so within it the bit-cost key runs again and the cheap prefix returns.
- **Holds under.** The 8-kind program space and the three stated mixes.
- **Status.** MEASURED.

### L16. Rotation costs bits in the exponent

- **Statement.** An exact rotation by an angle that is a rational multiple of a full turn with a
  power-of-two denominator costs one bit per quadratic extension. Archimedes' doubling costs one bit
  per halving. A general angle costs infinitely many bits. The six units are free.
- **Formula.** Not stated in a form that was run.
- **Artifact.** None.
- **Measured.** Nothing.
- **Holds under.** Unknown; no artifact.
- **Status.** STATED, NOT MEASURED. Recorded because it was asserted and may be needed later; it must
  not be read as a result of this work.

### L17. An element of F_p costs log2 p bits

- **Statement.** A field element over F_p costs log2 p bits. F_7 costs 2.807 bits, 0.193 bits more than
  a clean 3-bit store. Z[omega]/(7) is isomorphic to F_7 × F_7 and has zero divisors, so F_7 should be
  used directly rather than the quotient ring.
- **Formula.** cost(element) = log2 p.
- **Artifact.** The 2.807 figure is the E constant in `arith.py`, `norm.py` and `energy.py`, so it is
  in every cost in this document. The zero-divisor claim is witnessed by the factorizer:
  `factor_list(x²+x+1)` over F_7 returns (x+3)(x+5), so x²+x+1 splits and the ring is not a field.
- **Measured.** 2.807 bits per element (used throughout); 3 − log2 7 = 0.193; x²+x+1 splits into two
  linear factors over F_7.
- **Holds under.** Any F_p with p prime.
- **Status.** MEASURED for the two figures and the split; the "use F_7 directly" recommendation is
  DERIVED.

### L18. Multiplication by alpha in Z[omega] costs log2 N(alpha) bits, and units cost zero

- **Statement.** An algebraic integer multiplier alpha costs the log of its norm in bits; units are
  free because they do not change the lattice.
- **Formula.** cost(alpha) = log2 N(alpha).
- **Artifact.** None.
- **Measured.** Nothing.
- **Holds under.** Unknown; no artifact.
- **Status.** STATED, NOT MEASURED. It is consistent with L17 (a unit has norm 1 and costs 0 bits), but
  consistency is not a measurement.

### L19. Every number travels with its encoding

- **Statement.** A cost model is only as good as its primitives, and the primitives are a design
  decision. Four separate encoding decisions changed an answer in this work: the distortion ratio, the
  gzip V proxy, the factor-count key, and the primitive set. This is a rule about how numbers are
  reported, not a finding about the world.
- **Formula.** Report every cost with (a) the symbol set, (b) the cost per symbol, (c) which objects
  are free, and (d) which rewrite the cost is meant to price.
- **Artifact.** The primitive sets are stated at the head of the arithmetic sections of the project
  README, and each cost file names its own constants at the top.
- **Measured.** In this work the factor-count key changed the cheapest program in 37 of 57 domains, and
  the four languages disagreed on the factored-versus-expanded verdict for 446 of the 451 sampled
  polynomials that have a factored form.
- **Holds under.** Always.
- **Status.** A reporting rule, not a finding.

---

### Corrections made during the day, which supersede numbers circulated earlier

1. **Code-length sign error.** A sign error in the code-length term made H negative. Caught before any
   number was reported; H is verified against a manual −log2 p computation and against an untrained
   model (1.186 bits/bit, near the 1.0 uniform value).
2. **Polynomial divisor dropped the constant term.** Factors like (a+1) were never found, so factor
   counts came out too high. Corrected counts are in L6: 198 / 48 / 8, not 217 / 33 / 4. The
   per-domain figures shift slightly (mean 6.95 bits, 606 bits saved) and no conclusion changed.
3. **Fine-tuning figure.** The "never beats scratch by more than 11 bits" claim is wrong for the
   non-exact domain mult, which gains 575.3 bits. Corrected in L10.
4. **A non-code used as a cost.** The factor-count key produces descriptions that do not identify a
   function (L5). Its 3.7-bit mean is below log2 256 and cannot be a description length.

### What was not measured and is not claimed

- No thermodynamic measurement was made (L1).
- No run produced L16 or L18. They are stated.
- The step-versus-variables trade-off could not be tested: every program in the boolean and unrolled
  spaces takes exactly one transition per bit or exactly k steps, so a formulation cannot trade depth
  for variables there. A mixed space that could test it would need folded programs with p states and
  k/p steps competing against unrolled programs with k transitions and k steps.
- The witness for factoring in the arithmetic space exists only outside the family the identity
  applies to: 231 of 20,000 random degree-3 polynomials under the monomial-token language, 446 under
  node count, none of them a two-term sum of powers.

### Disagreements with the sections above, corrected and recorded

Two figures in the bounds framework above stood on older bases than the rest of the file. They are corrected in
place, so nobody reads the old one as current, and the old value and the reason it moved are kept here as the
record. The corrections are #668 and #670 applied to two lines that those changes left behind.

- **Bounds item 1, corrected.** It quoted `H 0.382839` at `N 159744`, `J flat 699524.2974`: the slice basis,
  before #670 put `codelen` and `compare` on one basis. Both now price the whole held file, and the same model
  reads `N 799744`, `H 0.381986`, `J 943859.2012`. The two are one model on two bases, not two measurements of
  one thing, and `N` and `H` have to be quoted from the same line. `V` (`79795`) did not move, so no conclusion
  drawn from the crossover changes shape: only the length of the text it is drawn over.
- **Bounds item 8, corrected.** It quoted `dV 120511 bytes`, `dH 0.477116`, `N pays 2020657`, measured before
  the companded 6-bit store became the default (#668). On the current store the same run reports `dV 79506
  bytes`, `dH 0.548582`, `N pays 1159440`. Both inputs to `N*` moved: the gap between the two stores' `V` fell
  from 120511 bytes to 79506, and `dH` rose from 0.477116 to 0.548582. The law did not change; the store did.
- **Not a disagreement: `k_B ln 2`.** The joules work above converts energy with `bits · k·T·ln2`, with
  `REFERENCE_KELVIN = 300.0` and `BIT_JOULE = BOLTZMANN * REFERENCE_KELVIN * LN2` in `src/lib.rs`. L1 converts
  entropy in `J/K` with `S / (k_B·ln 2)`, which carries no temperature. Same constant, two different
  quantities; the STATED status on L1 is not lifted by that section.
