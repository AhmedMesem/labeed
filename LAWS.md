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

**A limit on every `J` figure in this file.** `J` is measured on the model *before* it is written down: `H` comes
from the f64 weights, while the model a reader runs is the dequantised one, so the two are not the same model.
Measured on `corpus/ckpt-a.txt` at `N 799744` by `src/bin/readpath.rs`, the running model is dearer by 33.9 bits
at the six-bit default and by 8,260 bits at four bits a weight. At six bits `V` is identical on both sides, so that
delta is `N·dH` alone. Four bits is where the store stops being nearly free; that is a statement about the size of
the gap and not a recommendation against six. This is a caveat on a figure, not a law.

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

## 2027-01-02: description length, domain transfer and encoding (v2)

Supersedes the first version (`LAWS_2027-01-02.md`). Corrected after a prior-art check, under the
organising principle the user endorsed:

- A claim killed by a theorem or a definition is **deleted**. It is not a law, however true it is.
- A claim killed only by a measurement is **kept**, restated with the regime it holds in, because our
  measurement in a different setting can still be true.
- An internal inconsistency is fixed in the **wording**, and the measurement is left alone.

**Count.** v1 had 18 entries covering 19 numbered items. v2 has **10 laws** (L3, L6, L7-L8, L9, L10,
L11, L14, L15, L16, L18), **2 prior-art records that keep their measurements** (L12, L13), and
**6 deletions** (L1's inequality, L2, L4, L5, L17, L19). The original numbering is kept so the
archive, the README and earlier discussion still resolve; a gap in the numbering means a deletion,
listed in full at the end of the laws.

**Status legend.** MEASURED: an artifact produced the number and is named in the entry. DERIVED: it
follows from the stated cost model rather than from data. STATED: asserted, no artifact from this
work; never to be read as a result.

**Reporting rule R1 (formerly L19).** Every number travels with its encoding. Four encoding decisions
changed an answer in one day: the distortion ratio, the gzip V proxy, the factor-count key, and the
primitive set. So every cost below is written with (a) the symbol set, (b) the cost per symbol,
(c) which objects are free, and (d) which rewrite the cost prices. This is a rule about how numbers
are reported, not a finding about the world, which is why it is a rule and not a law.

### Definitions

**D1. Two W (Zurek 1989; Shannon 1948).** Description entropy and value entropy are different
quantities. A description is a string and its entropy is the number of bits in it. A value ranges over
a set and its entropy is the log of the size of that set. Entropy and bits are one quantity up to
k_B ln 2: bits = S / (k_B ln 2). The two-quantity claim is Zurek's physical entropy, S_phys = H + K
("Algorithmic randomness and physical entropy", Phys. Rev. A 40, 4731, 1989). The coding half is
Shannon's source coding theorem ("A Mathematical Theory of Communication", BSTJ 27, 1948), whose bound
is on expected length, not on the length of each description (Grunwald, "A Tutorial Introduction to
the Minimum Description Length Principle", §2.2.3).

v1 added an inequality, `bits_description(expr) >= bits_value(expr)` for every expression, and a
measured witness for it. That is dropped. It held only because the node cost base log2 11 = 3.459
exceeded the energy base log2 7 = 2.807, so it compared two arbitrary bases rather than two kinds of
entropy, and it is false for a different pair. The two-W distinction survives as a definition.

**D2. J.** J = N·H + 8·V + log2(M), as LAWS.md line 1 states it, priced by a local implementation in
every case below; no repo binary was used or available.

**Cost-model constants used below (stated, not laws).** E = log2 7 = 2.807 bits per F_7 element;
M = log2 10 = 3.322 bits per monomial token; F = log2 3 = 1.585 bits per factor marker;
N = 1.585 bits per norm symbol; 3.459 bits per tree node over an 11-symbol alphabet. That an element
of a set of size p costs log2 p bits is the definition of a fixed-length code, so it appears here as a
constant and not as a finding (see the deletion of L17).

---

### L3. The sum-of-powers identity is cheaper expanded, for two-term sums of powers, under all four cost languages tried

- **Statement.** For x^k + y^k over F_7 with k = 1..6, the expanded form costs fewer bits than the
  factored form under each of the four cost languages tried. The statement is restricted to two-term
  sums of powers. It says nothing about factoring in general, and it is a fact about these encodings,
  not an encoding-independent one: all four charge a factor marker plus a monomial token per term, so
  a factorization that replaces two monomials with three factors is charged for the extra factor. v1
  claimed encoding-independence; that clause is deleted, since R1 says the verdict belongs to the
  encoding.
- **Formula.** Four models, each defined at the head of its script: monomial tokens
  (`arith.py`: E, M, F); the norm primitive (`norm.py`: adds N, and merges two linear factors into a
  homogeneous quadratic norm when that is cheaper); tree node count (`nodes.py`: 3.459 bits per node
  over {x, y, +, ×, 0..6}); energy (`energy.py`: bits = log2 energy, energy(x) = 7,
  energy(A·B) = energy(A)·energy(B), energy(A+B) = energy(A)+energy(B)).
- **Artifact.** `arith.py`, `arith_a7.py`, `results/A7.json`, `norm.py`, `nodes.py`, `energy.py`.
- **Measured.** x³+y³: monomial-token 12.26 expanded against 41.53 factored; norm primitive 12.26
  against 21.04; node count 38.05 against 51.89; energy 9.42 against 11.01, 11.42 or 15.42 depending
  on which factored form and which constant convention is priced:
  - 11.01 = log2(14·147), the identity as written, (x + y)(x² − xy + y²), constants free;
  - 11.42 = log2(14³), the complete split over F_7, (x + y)(x + 2y)(x + 4y), constants free;
  - 15.42 = the complete split with every F_7 coefficient charged energy 7.
  v1 printed 11.42 without saying which form it priced. Both 11.01 and 11.42 are above the expanded
  9.42, so the verdict is the same under either. Over k = 1..6 the verdict holds for every k under the
  monomial-token language (`A7.json`) and the norm primitive, and for every k where a factored form
  exists at all under node count and energy (k = 3 and k = 5; for the other k those two languages find
  no split and record a tie rather than a factored price). Every number here is reproduced by
  `arith_a7.py`, `norm.py`, `nodes.py` and `energy.py`.
- **Prior art, and the resource that is being priced.** There is no established name for "expanded
  beats factored in description length", and the established counterpart points the other way:
  multiplicative complexity (Lovett, "Computing Polynomials with Few Multiplications", Theory of
  Computing 7, 185-188, 2011) makes factoring the cheap move when multiplications are the resource.
  The observation is true of four token-count encodings and false of the algebraic-complexity model,
  which is why the primitive set is named in the same line as the verdict. The principle it
  instantiates is MDL's: a rewrite is free only if the grammar contains it.
- **Holds under.** F_7; k ≤ 6; the four stated primitive sets; the factored figures price the complete
  split over F_7 unless marked.
- **Status.** MEASURED (`A7.json`, and the printouts of `nodes.py`, `norm.py`, `energy.py`). The
  identity x³ + y³ = (x + y)(x² − xy + y²) is DERIVED, not measured: it is algebra.

### L6. A boolean ANF is multilinear, so no power identity can appear in it

- **Statement.** Every ANF is multilinear: no variable appears with exponent above 1, because the ANF
  is the Zhegalkin polynomial (1927) and x² = x over F_2. So x³ cannot occur in any boolean
  description, and no search can find a cube identity because x^3 = x over F_2 leaves no distinct cube monomial to factor. Consequently the
  irreducible factor counts over F_2 and over F_4 are identical.
- **Formula.** deg_v(ANF) ≤ 1 for every variable v.
- **Artifact.** `factor.py` (Möbius transform to ANF, multivariate division by linear forms, factor
  counting); `func_cost.py`; `results/func_cost.json`.
- **Measured.** Over F_2: 2 functions with no factors, 198 with one, 48 with two, 8 with three. Over
  F_4 identical, zero differences on all 256. Mean costs over the 256 functions: monomial key 15.00
  bits, F_2 factor key 3.70, F_4 factor key 7.38, factored with the factor identity charged 16.02.
- **Proof step, completed.** v1 asserted the F_2/F_4 identity and gave only the argument for linear
  factors. Three parts now:
  1. *Completeness of the counts.* At degree ≤ 3 over a field, a polynomial with no linear factor is
     irreducible, so division by linear forms is exhaustive and the counts above are complete
     irreducible counts. The factorizer divides by linear forms only; that limitation matters at
     degree ≥ 4 and is recorded under the deletions, and it does not touch the 256 functions here.
  2. *The identity.* If a multilinear F_2 polynomial had an F_4-linear factor not defined over F_2,
     its Frobenius conjugate would divide it too, and the product of the two conjugates would carry a
     squared variable. A multilinear polynomial cannot have one. So every F_4 factor of a multilinear
     F_2 polynomial is already defined over F_2, and the counts coincide.
  3. *The general count.* An irreducible of degree n over F_q factors over F_{q^k} into factors of
     degree n/gcd(n,k) (Lidl and Niederreiter, *Finite Fields*, Ch. 3, "Factorization of Polynomials"),
     which is the standard form of the count for a two-term form x^n + y^n. The linear factors are
     counted by |{t in F_p^* : t^k = −1}|, a count in the cyclic group of order p − 1. For p = 7 that
     is 1, 0, 3, 0, 1, 0 for k = 1..6, exactly the linear-factor column measured in the arithmetic
     space, so the two-term-form counts are group-theoretic predictions and not coincidences of the
     factorizer. The prior-art check adds the matching finite check for part 2: a degree-2 factor of a
     three-variable multilinear polynomial uses at most two variables and so cannot split over F_4,
     with no counterexample among the 256 multilinear polynomials of degree ≤ 2 in three variables.
- **Holds under.** Boolean functions of (a,b,s); any field of characteristic 2 for part 2.
- **Status.** Counts MEASURED. Parts 2 and 3 DERIVED, part 3 with the citation.

### L7-L8. Word factorization: a periodic program is a power of a primitive word, and that is a run-length code

*(Merged in v1 as properties of one space; rewritten here. The v1 conclusion that the space "cannot
falsify" the fewest-variables claim is not a result and has moved to the validity limits.)*

- **Statement.** In a space of k-position programs over a fixed alphabet, a program whose word has
  period p is a power of a primitive word: w = u^(k/p) with u the unique primitive root. Every
  nonempty word is a power of a uniquely determined primitive word (Lischke, "Primitive words and
  roots of words", Acta Univ. Sapientiae Informatica 3(1), 2011, §1; standard attribution
  Lyndon–Schützenberger 1962). So it can be written as the root once plus a repeat count instead of k
  times. That is a run-length code,
  and at 3 bits per transition the saving is exactly 3(k − p) − ceil(log2(k/p)) bits. It is the
  free-monoid analogue of a factored form: repetition is compressed, and no exponent above 1 appears,
  so it is not the algebraic identity and does not contradict L6.
- **Formula.** folded(p) = 3p + ceil(log2(k/p)) + 1; expanded = 3k + 1; saving = 3(k − p) −
  ceil(log2(k/p)). No separate code is charged for p: with k fixed and n = k/p encoded, p is
  recoverable from n, so omitting it is legitimate.
- **Artifact.** `unrolled.py` (8-kind alphabet: carry, borrow, no-state, and, or, hold, flip,
  constant-zero; MITM joined on the middle state s4), `mixed.py`; `results/U.json`,
  `results/U_synth.json`, `results/M.json`.
- **Measured.** k = 8: p = 1 gives 7 bits against 25 expanded, saving 18, exact on 8,000 held-out
  examples; p = 2 saves 16; p = 4 saves 11; p = 8 saves 0. Every program verified exact on held-out
  data; 13 domains in the mixed space.
- **Holds under.** The 8-kind alphabet and the stated costs. nand, nor and mult have no exact program
  in that alphabet.
- **Status.** Savings MEASURED. The observation that within this space the variable count equals p and
  the cost is strictly increasing in p is DERIVED from the cost model, and its consequence is a limit
  on the experiment, not a finding about programs.

### L9. Transfer: the same rule costs zero parameters, a new parameter is free, a new rule is graded

- **Statement.** Transfer is a number of bits. A target whose rule is the same rule at a different
  width costs no new parameters. A target that adds a parameter to the same structure is free as well.
  A target with a new rule costs new parameters, and the amount is graded by structural distance. The
  operational definition of "a new rule" is a target whose cheapest add-on costs at least as much as a
  fresh law. The concept is not ours: transfer measured as conditional Kolmogorov complexity, "the
  amount of information one task contains about another", with the argument that "sequential transfer
  is always justified", is Mahmud and Ray, "Transfer Learning using Kolmogorov Complexity", NIPS 2007.
  The data-versus-parameters crossover that J's N·H against 8V expresses is standard too, in different
  units (Chinchilla, Hoffmann et al. 2022, arXiv:2203.15556; Llama 3, N*(C) = 0.299 C^0.537,
  arXiv:2407.21783 §3.2.1). What is ours is the measured threshold at which an add-on stops being a
  parameter and becomes a rule.
- **Formula.** J = N·H + 8·V + log2(M); ΔJ = J(target | source) − J(target from scratch).
- **Artifact.** `rnn.py` (recurrent bit-algorithm learner), `run.py`; `results/T.jsonl`, `A.jsonl`.
- **Measured.** add mod 2^9 and 2^10: zero new parameters, J = 3.4 bits against 10,002.2 from scratch,
  ΔJ = −9,998.8. xor: rank-1 add-on, 64 parameters, 516.9 bits, ΔJ = −9,484.4. sub mod 2^8: rank-8
  add-on, 512 parameters, 4,678.4 bits, ΔJ = −5,323.6. mult mod 2^8: no add-on up to 2,048 parameters
  reaches exactness, and the best one costs 127,386.8 against 36,617.9 for a fresh law, ΔJ = +90,768.9.
  The line between "new parameter" and "new rule" sits between 4,096 and 16,384 bits of add-on, that is
  between one third and 1.3 times the base model's own 10,000 bits.
- **Holds under.** N = 64,000 held-out output bits, V = 1,250 base model, 4 seeds per condition, the
  stated cost model. The threshold is a measurement in one family of models, not a theorem.
- **Status.** MEASURED. Prior art for the concept (Mahmud & Ray 2007); the threshold is this work's.

### L10. Transfer appears only as a small edit, in this regime

- **Statement.** In a small model on synthetic domains, priced with a crude two-part code that charges
  8 bits per parameter, transfer shows up in J only when the target can be written as a small edit of
  the source. Full fine-tuning re-specifies the trunk, pays the parameter cost a second time, and on
  an exactly-solved domain cannot beat training from scratch by more than about a bit. This is a
  statement about this regime and this code. It is **not** the claim that fine-tuning does not help:
  where both models are far from exact the data term dominates and fine-tuning helps a great deal.
- **Prior art and the status of the 8V charge.** Yosinski, Clune, Bengio and Lipson, "How transferable
  are features in deep neural networks?", NIPS 27 (2014), found that initialising with transferred
  features from almost any number of layers gives a generalisation boost that lingers after
  fine-tuning, and that transfer from distant tasks still beats random features; the direction of our
  numbers agrees and their size is set by our code, not by the domain. The 8 bits per parameter is a
  crude two-part code, and refined MDL supersedes it with a parametric-complexity charge of order
  (d/2)log n (L12; Grunwald, "A Tutorial Introduction to the Minimum Description Length Principle",
  §1.4, crude and refined MDL). At our sample size
  the two nearly coincide: for V = 1,250 parameters and N = 64,000 samples, (V/2)log2 N = 9,978.6 bits
  against 8V = 10,000, 21 bits apart. That coincidence is why the crude code gave a usable answer here,
  and it is DERIVED arithmetic, not a measurement.
- **Formula.** J = N·H + 8·V + log2(M) charges 8 bits per parameter on every description.
- **Artifact.** `results/T.jsonl`.
- **Measured.** Fine-tuning against scratch: add mod 2^9 gains 1.2 bits, add mod 2^10 gains 0.8, xor
  gains 0.0, sub loses 10.0. mult mod 2^8, which is not solved exactly, gains 575.3 bits. The
  "never more than 11 bits" form v1 carried is withdrawn; it held only for the exactly-solved domains.
- **Holds under.** As in L9.
- **Status.** MEASURED, and regime-limited by construction.

### L11. Rule level and network level are different measurements

- **Statement.** A rule written as a program costs two to three orders of magnitude fewer bits than a
  network that computes the same function on the same data. J applied to networks therefore measures
  the network, not the rule, and a transfer number computed on networks is a statement about
  parameters, not about bits of rule. Pricing a network by its description length, weights plus data,
  is Hinton and van Camp, "Keeping neural networks simple by minimizing the description length of the
  weights", COLT 1993, which states that "the number of bits in a weight is then log p"; the gap
  between a short program and a parameter-heavy network for the same function is the standard
  Occam/MDL point (Blumer, Ehrenfeucht, Haussler, Warmuth, "Occam's Razor", IPL 24, 377-380, 1987).
  Neither is a finding of this work.
- **Formula.** Program cost = 3 bits of length + 3 bits per monomial + 1 bit for the initial state.
- **Artifact.** `grammar.py` (exhaustive search of 131,072 one-bit-state programs); `results/G.json`.
- **Measured.** Programs recovered exactly: and 10 bits, xor 13, add 25, sub 31. The trained network on
  the same held-out data costs J = 10,003 bits.
- **Holds under.** Closed domains with exactly statable rules; one-bit state machines over (a,b).
- **Status.** MEASURED. The objective is prior art (Hinton & van Camp 1993); the gap between the two
  levels in bits is this work's.

### L14. Recognition dominates, near transfer is small, unrelated transfer is zero

- **Statement.** In a stream of domains, most of the saving from a learned prior is identical-program
  recurrence, which is recognition and not generalisation. Near transfer contributes a small amount.
  Unrelated domains save nothing and cost about what the whole space costs. The components are all
  named in prior work: Levin's universal search ("Universal Sequential Search Problems", Problems of
  Information Transmission 9(3), 1973) already orders programs by a prior; the recognition/generation
  split and cross-task library reuse are DreamCoder's framing (Ellis et al. 2021); negative transfer
  is Rosenstein, Marx, Kaelbling and Dietterich, "To Transfer or Not To Transfer", NIPS 2005 workshop,
  which reports that "transfer learning may actually hinder performance if the tasks are too
  dissimilar"; and no-free-lunch (Wolpert and Macready, IEEE Trans. Evol. Comp. 1(1), 1997) already
  says no order is better on average. One tension is worth stating: Mahmud and Ray's "sequential
  transfer is always justified" is asymptotic, while the split below is finite-sample. What is not
  prior art is the size of each component in bits, in this space, on these mixes.
- **Formula.** saving = log2(candidates under the fixed order) − log2(candidates under the prior).
- **Artifact.** `stream.py`, `orders.py`; `results/S_stream.json`, `O.json`.
- **Measured.** Of 75.9 bits saved over 12 domains: 56.8 from identical-program recurrence over 4
  domains, 18.5 from near transfer over 7 domains, 0.6 from a novel program. Unrelated domains cost
  15.6 bits per domain (mean log2 of candidates, 14 domains, `S_stream.json`) against a 17-bit ceiling
  for the entire 131,072-program space; the replay in `O.json` gives 15.1 for the same class.
- **Holds under.** Three stated mixes, 15 domains each, last 5 of each held out.
- **Status.** MEASURED, and distribution-specific: no-free-lunch means the split says nothing about the
  average over all distributions.

### L15. Similarity-first is the usable search order here; variable count is not

- **Statement.** Ordering candidates by agreement with rules already found beats ordering by variable
  count and beats ordering by bit cost, in this space. Variable count is not a usable key because
  almost the whole space shares one value of it. This is a statement about the distributions tried, not
  about orderings in general: Levin search already prescribes a universal order, no-free-lunch already
  forbids an order that wins everywhere, and the analogy prior itself is established (Battleday and
  Griffiths, "Analogy as Nonparametric Bayesian Inference over Relational Systems", arXiv:2006.04156,
  where the bias scales with the number of times the structure has been seen).
- **Formula.** candidates examined = rank of the first exact program under the ordering.
- **Artifact.** `orders.py`; `results/O.json`.
- **Measured.** Over 45 domains, sum of log2(candidates): similarity-first 385.8 bits, variable-first
  613.4, cost-first 599.0. The variable key puts 130,560 of 131,072 programs (99.6%) in a single
  vars=3 block, so within it the bit-cost key runs again and the cheap prefix returns. The finding is
  an entropy statement: a key that places 99.6% of the mass in one bucket carries about 0 bits, so it
  cannot order anything.
- **Holds under.** The 8-kind program space and the three stated mixes.
- **Status.** MEASURED, and distribution-specific.

### L16. Rotation costs bits in the exponent, for angles named in the required form

- **Statement.** An exact rotation by a rational multiple of a full turn with a power-of-two
  denominator costs one bit per quadratic extension. Archimedes' doubling costs one bit per halving.
  The six units are free. v1 added "a general angle costs infinitely many bits", which is false as
  stated: any angle anyone can name can be written down, and its description length is whatever its
  name costs. The claim survives only for angles that are not computable in the required form, that is
  for angles with no finite expression of the allowed kind. That is a statement about a class of names,
  not about angles, and it is the only form in which the sentence is kept. The bit-cost framing itself
  is standard and is not a result: specifying a computable real to precision 2^-b costs b bits,
  computing the b-th bit of a fixed algebraic number is in C=NC1 (Datta and Pratap, "Computing Bits of
  Algebraic Numbers", arXiv:1112.4295), and "one bit per halving" is the definition of a dyadic
  rational.
- **Formula.** None in a form that was run.
- **Artifact.** None.
- **Measured.** Nothing.
- **Holds under.** Unknown; no artifact.
- **Status.** STATED, NOT MEASURED. It must not be read as a result of this work.

### L18. A unit of Z[omega] is free; for a general algebraic integer the house, not the norm, governs bit growth

- **Statement.** Multiplying by a unit of Z[omega] costs no bits, because a unit is a root of unity: it
  permutes the lattice and changes no magnitude, and its norm is 1. For a general algebraic integer
  alpha the norm is not the right measure of bit growth. The house and the Mahler measure govern how
  fast the powers of alpha grow; the norm bounds the product of the conjugates and says nothing about
  the largest of them. v1's "cost = log2 N(alpha)" is right for units and wrong in general.
- **Formula.** M(alpha) = |a_n| · prod max(1, |alpha_i|) over the conjugates; house = max |alpha_i|;
  logarithmic Mahler measure h(alpha) = log M(alpha)/d.
- **The general measure, and the counterexample.** The height that governs bit growth is the house and
  the Mahler measure, not the norm (Voutier, "An effective lower bound for the height of algebraic
  numbers", Acta Arith. 74, 81-95, 1996). "Free" is exactly Kronecker's theorem: M(alpha) = 1 iff
  alpha is a root of unity. In Z[sqrt 3] the fundamental unit 2 + sqrt 3 has norm 1 and house about
  3.732, so multiplying by it costs about 1.9 bits per step, not zero. Z[omega] looks right only
  because its six units are roots of unity. (The 1.9 bits is arithmetic from the house, DERIVED, not
  a measurement.)
- **Artifact.** None.
- **Measured.** Nothing.
- **Holds under.** The units of Z[omega] (the six of them, roots of unity); the general case is
  governed by the Mahler measure.
- **Status.** STATED, NOT MEASURED.

---

### Prior art, kept as records with their measurements (not laws of ours)

#### L12. The arbitrary-code problem in J is solved in the literature

- **Record.** v1 wrote "J has no encoder term, so a re-encoding is scored as free transfer" as an open
  decision. It is not open. The problem is stated and closed in refined MDL: "since the description
  length L(H) of any fixed point hypothesis H can be very large under one code, but quite short under
  another, our procedure is in danger of becoming arbitrary" (Grunwald, "A Tutorial Introduction to
  the Minimum Description Length Principle", §1.4, "Crude and Refined MDL"). The fix is the normalized
  maximum likelihood code (§2.5.3, "NML as an Optimal Universal Model"), whose parametric complexity
  is of order (d/2)log n for d parameters and n samples, not 8V; cite Rissanen, "Fisher information
  and stochastic complexity", IEEE Trans. IT 42 (1996), with the crude-versus-refined distinction from
  Rissanen 1984. Hinton and van Camp (COLT 1993) name the same gap for networks: "the number of bits in
  a weight is then log p, provided we ignore the cost of defining the quantization". The gap is in J as
  written, not in the field.
- **Formula.** refined charge = (d/2)·log2 n, against the crude 8V.
- **Artifact.** `classify.py`; `results/C.jsonl`.
- **Measured (kept).** sub mod 2^8 by re-encoding costs 3.8 bits; identity transfer on add mod 2^9
  costs 3.4 bits. The difference, 0.4 bits, is data code, not encoder code.
- **Holds under.** As in L9.
- **Decision (2027-01-02, with v2).** `8V` stays, and refined MDL's `(d/2)·log2 n` is not adopted as the
  charge. `8V` is a code and `(d/2)·log2 n` is a bound: `J` claims to be the length of an actual description,
  something that can be written out and shipped, and `8V` is the measured number of bits in the file.
  Parametric complexity is an asymptotic bound, so charging it inside `J` would make `J` an upper bound on a
  length rather than a length, which is a different object. Refined MDL was built for model selection in the
  asymptotic regime, not for pricing a file.
- **What travels with every `J` figure because of it.** `8V` does not depend on `n`, so it is crude as a
  selection criterion, and the crossover `N* = 8·dV/dH` is a statement about this code rather than about an
  asymptotically optimal one. That limit belongs beside the number and not left implicit.
- **Consequence for the record above.** A re-encoding scored as free transfer is now a stated property of this
  code, not a gap in it.
- **Status.** The measurement is MEASURED. The resolution is CITED, not ours. The charge is DECIDED: `8V`, as
  above, and that decision is a record rather than a measurement - it changes no figure.

#### L13. Prior break-even is a mixture-code question

- **Record.** The concept is inductive bias learning, Baxter, "A Model of Inductive Bias Learning",
  JAIR 12 (2000): a hypothesis space learned from m tasks performs well on novel tasks in the same
  environment, with bounds in m. The hierarchical-prior-over-programs version is Liang, Jordan and
  Klein (2010) and DreamCoder (Ellis et al. 2021). The v1 accounting (prior bits divided by saving per
  domain) is the right order of magnitude and the wrong object. The correct accounting is a single
  mixture (prequential) code over the library, in which a domain is coded by its probability under the
  mixture, so the library is paid once and shared, rather than two separate two-part codes added
  together; the mixture code is never worse than the best two-part code by more than a constant
  (Grunwald, §2.5.1-2.5.3), so the break-even computed this way overstates the prior's cost. The
  correction is DERIVED, not computed; the numbers below are the two-part approximation.
- **Formula.** break-even ≈ prior bits / mean saving per domain (two-part approximation to the mixture).
- **Artifact.** `loop.py`, `analyse.py`; `results/L.json`.
- **Measured (kept).** Similarity-first prior, 48 bits, saving 6.33 bits per domain: break-even 7.6
  domains. Generalisation only (excluding identical-program recurrence), 19.2 bits saved against a
  48-bit prior: about 20 domains. With the three seed rules charged as well, 96 bits against 7.38 bits
  per domain: 13.0 domains, just past the end of the 12-domain sequence.
- **Holds under.** The 12-domain sequence and 3-seed prior of `loop.py`; the stated pricing.
- **Status.** Measurements MEASURED. Framing CITED (Baxter 2000). Mixture-code correction DERIVED.

---

### Deleted from the first version, with the theorem or definition that killed each

**L1's inequality.** Deleted. `bits_description >= bits_value` held only because the node base (11)
exceeded the energy base (7); it compares two arbitrary bases, not two kinds of entropy, and fails for
another pair. The two-W distinction survives as definition D1, with the citations to Shannon 1948 and
Zurek 1989. Its witness (38.05 against 9.42 bits, ratio 4.04) is withdrawn with it.

**L2. Multiplication accumulates bits, addition costs at most one.** Deleted. `bits(A+B) =
log2(2^a + 2^b)` is the log-sum-exp identity applied to the energy rule, that is the definition of the
sum's energy, not a law about descriptions. The inference from it, "the cheapest form of an expression
is the one with the fewest multiplications, and any factoring adds multiplications", is false:
x² − y² needs two multiplications expanded and one factored, (x + y)(x − y). The measured line
(9.42 bits, exactly +1.00 for the sum) was arithmetic on the energy rule and is withdrawn with the law.

**L4. Factor count equals the number of MITM joins on the identity.** Deleted. It is the factor
theorem: over a field, a linear factor of a two-term form corresponds to a projective zero, so the
equality of the two counts is a theorem, not a measurement. The correction that matters more than the
law: **no meet-in-the-middle search was run in the arithmetic space.** `join_count` enumerates the
projective zeros of x^k + y^k directly and counts them; the identity was never used as a join
condition, and no split search exists in `arith.py`. The only MITM run today is in `unrolled.py`,
joined on the middle state s4 in the boolean program space. The counts themselves stand as arithmetic
(1, 0, 3, 0, 1, 0 linear factors for k = 1..6 over F_7, reproduced by `arith_a7.py`), and their
group-theoretic prediction is recorded in L6.

**L5. Factor count is not a description length unless the factors are named.** Deleted. It is Kraft's
inequality plus counting: a code that assigns fewer distinct codewords than there are objects cannot be
injective, so a mean length below log2 256 = 8 bits for 256 objects is not a length. The measurement
stays as the record of a correction (corrections, item 4): 8 distinct (degree, factor-count)
descriptions for 256 functions, largest class 96, mean 3.7 bits. Charging the factor identity at
program level gives 26.0 bits against 25.1 for the monomial form; per function in the 256-function
table the same comparison is 16.02 against 15.00. `func_cost.py` reproduces the table and its means.

**L17. An element of F_p costs log2 p bits.** Deleted. It is the definition of a fixed-length code
over p symbols, and the comparison between F_7 and Z[omega]/(7) is the Chinese remainder theorem plus
the definition of a field. The constant 2.807 bits stays where it belongs, in the cost-model constants
above, since it prices every arithmetic number in this document. The computation that x² + x + 1
splits over F_7, so the quotient ring is not a field, stands as a computation and needs no law.

**L19. Every number travels with its encoding.** Deleted as a law, kept as reporting rule R1 at the
head of this document. It is a rule about how numbers are written down, not a finding about the world,
and calling it a law made an encoding-independence claim elsewhere in v1 (L3) look consistent when it
was not.

**One further correction found while completing L6's proof step.** The arithmetic factor counts in
`A7.json` for k ≥ 4 are counts of factors found by linear division, not irreducible counts: over F_7,
x⁶ + y⁶ = (x² + y²)(x⁴ − x²y² + y⁴) and neither factor has a linear factor, so the recorded count of 1
for k = 6 understates the true count, which is at least 2. At degree ≤ 3, where L6's counts live,
linear division is exhaustive and the counts are complete. No surviving entry depends on the
arithmetic counts for k ≥ 4.

---

### What is new

Three candidates, and nothing else.

1. **The parameter-versus-rule threshold, as a measured number.** Transfer as conditional description
   length is Mahmud and Ray (NIPS 2007); what they do not give is the point at which an add-on stops
   paying for itself and a new law becomes cheaper. Measured here at 4,096 to 16,384 bits of add-on,
   between one third and 1.3 times the base model's own 10,000 bits (L9). It is a measurement in one
   family of models on synthetic domains, and it is offered as such.
2. **The F_2/F_4 factor-count identity for multilinear boolean functions** (L6), now that the proof
   step is complete. Standard finite-field theory makes the statement true; what is ours is the
   measurement on all 256 functions of three variables and the consequence for boolean program spaces,
   namely that no search over them can find a cube identity: over F_2, x³ = x, so there is no distinct
   cube monomial to factor in the first place.
3. **Using total description length to choose storage precision, rather than to validate a precision
   chosen by hardware, at LLM scale.** Hinton and van Camp's 1993 objective applied where nobody
   applies it: the width of a weight or of an accumulator becomes a parameter of the code, set by J,
   instead of a constant fixed by the machine. The objective is not new as an objective: MDL pruning,
   L0 regularisation and rate-distortion quantization all price bits against loss. What no lab report
   does is choose the width that way. DeepSeek-V3 (arXiv:2412.19437, §3.3.2-3.3.3), Llama 3
   (arXiv:2407.21783, §6.2), Qwen2.5/Qwen3 and Kimi K2 all fix FP8, INT8 or BF16 by hardware and
   validate accuracy afterwards. This is an engineering gap, not a theoretical one. The theory already
   covers it; the practice does not.

---

### Corrections that stand

1. **Code-length sign error.** A sign error in the code-length term made H negative. Caught before any
   number was reported; H is verified against a manual −log2 p computation and against an untrained
   model (1.186 bits/bit, near the 1.0 uniform value).
2. **Polynomial divisor dropped the constant term.** Factors like (a + 1) were never found, so factor
   counts came out too high. Corrected counts: 198 / 48 / 8, not 217 / 33 / 4. Per-domain mean 6.95
   bits and 606 bits saved, not 6.89 and 607. No conclusion changed.
3. **Fine-tuning figure.** "Never beats scratch by more than 11 bits" is wrong for the non-exact
   domain mult, which gains 575.3 bits. See L10.
4. **A non-code used as a cost.** The factor-count key produces descriptions that do not identify a
   function. Its 3.7-bit mean is below log2 256 and cannot be a description length. See the deletion of
   L5.
5. **No MITM in the arithmetic space.** `join_count` enumerates zeros; the identity was never used as
   a join condition there. See the deletion of L4.
6. **The energy figure for x³ + y³.** v1's 11.42 prices the complete split over F_7 (14³); the identity
   as written prices at 11.01 (14·147). Both are above the expanded 9.42. See L3.

### What was not measured and is not claimed

- No thermodynamic measurement was made. D1 is a citation.
- No run produced L16 or L18. They are stated, and their scope is restricted in the entries.
- The step-versus-variables trade-off could not be tested. Every program in the boolean and unrolled
  spaces takes exactly one transition per bit or exactly k steps, so a formulation cannot trade depth
  for variables there. A space that could test it needs folded programs with p states and k/p steps
  competing against unrolled programs with k transitions and k steps. In the unrolled space the
  variable count equals the period and the cost rises with it by construction, so that space cannot
  separate the two criteria: a validity limit of the experiment, not a result.
- The witness for factoring in the arithmetic space exists only outside the family the identity applies
  to: 231 of 20,000 random degree-3 polynomials under the monomial-token language, 446 under node
  count, none of them a two-term sum of powers.
- The threshold in L9 and the orderings in L15 are measurements in one space and one cost model. They
  are not claims about transfer or search in general.
