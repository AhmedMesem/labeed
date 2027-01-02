# The four objects on text, and the two things the space changes

`src/bin/arms.rs`. The same four objects as `../transfer/arms.md`, in the space that has room for
them: a text, where `N·H` is hundreds of thousands of bits a domain and a hundred-byte store is 800.

**The candidate loop is the search**, and it is `src/bin/online.rs`'s: a solution is a map, a move is
one chunk's training, a candidate is accepted only when

    ΔJ = N_chunk·ΔH_chunk + N_replay·ΔH_replay + 8·ΔV < 0

so the search has an elite set (accepted maps), a rejected set (refused candidates), and a `J` per
candidate. The four objects are over that set: penalty features (16-bit windows common among refused
candidates' worst positions, down-weighted in the next candidate's training), injected patterns
(windows common among accepted candidates' best positions, added as rows), the delta (a rank-4
correction trained on the chunk instead of a retrain), and the cheap classifier (a threshold on `H`
over a 512-byte probe, which decides which candidates are never priced).

## The finding, in one sentence

**There is no best stored object in general: the ranking inverts between the two spaces, and what
transfers is narrower and mechanical - an object that does not touch the answer cannot lose, and the
bad filter is the evidence.** Everything below is the support for that sentence: the penalty object is
first in one space and last in the other, the pattern object loses in both for different reasons, the
delta and the composite lose in both, and the one object that never loses is the one that only decides
what an evaluation costs.

## The grain, which is a result and not a workaround

**One pass over a chunk moves a weight by about 1e-4 and the map's byte quantum is 1/8 = 0.125, so a
candidate that has had one pass is bit-for-bit the map it started from: ΔV = 0, ΔH = 0, ΔJ = +0.0.**
The gate is not refusing there, it is blind, and a run at the default reads as a refusal of
everything. `SWEEP` measures the resolution per text: one chunk (32,768 bytes), 512 positions a pass.

| passes | bytes written on B | ΔH on B | bytes written on A | ΔH on A |
|---|---|---|---|---|
| 1, 2, 4 | 0 | +0.000000 | 0 | +0.000000 |
| 8 | 0 | +0.000000 | 1 | -0.002104 |
| 16 | 13 | +0.006067 | 19 | +0.010801 |
| 32 | 52 | +0.001040 | 59 | +0.001176 |
| 64 | 130 | +0.054763 | 141 | +0.055740 |
| 128 | 202 | +0.026566 | 199 | +0.065958 |

**The minimum differs between the two texts**: the first byte appears at 8 passes on A and at 16 on B.
The gate's resolution is a property of the text it is reading, not a fixed grain, because the
gradient's size is. And at the pass count where a byte first appears, the chunk's own `H` moves the
wrong way on B (+0.0061) and only just the right way on A (-0.0021): a candidate is not a small
improvement, it is a jump.

## The arms

Two domains: A = Pride and Prejudice (#1342), trained on bytes 0..500,000; B = Moby Dick (#2701),
streamed from bytes 200,000..600,000. Held: 60,000 bytes each, N 479,984 each. EPOCHS=20 (A),
CHUNK=32768, PER_CHUNK=512, CHUNK_EPOCHS=40, RATE=0.5, seed 11. The control is a map trained on B
alone with the arm's whole budget, 327,620 position steps.

| arm | accepted | priced / screened | store | H A | H B | J B | vs equal control | vs the old control |
|---|---|---|---|---|---|---|---|---|
| baseline | 4 | 12 / 0 | 0 B | 0.830448 | 0.828129 | 399,804.6901 | +15,222.8253 | +19,280.0736 |
| penalty | 7 | 12 / 0 | 45 B | 0.809920 | 0.802873 | 388,042.5305 | +26,984.9850 | +31,042.2332 |
| patterns | 2 | 12 / 0 | 48 B | 0.864506 | 0.860627 | 415,787.2190 | -759.7036 | +3,297.5447 |
| classifier | 4 | 5 / 7 | 8 B | 0.830448 | 0.828129 | 399,868.6901 | +15,158.8253 | +19,216.0736 |
| delta | 2 | 12 / 0 | 128 B | 0.882921 | 0.881276 | 426,338.6070 | -11,311.0915 | -- |
| composite | 1 | 5 / 7 | 777 B | 0.885636 | 0.883241 | 432,473.9344 | -17,446.4190 | -- |
| bad filter | 0 | 4 / 8 | 8 B | 0.886860 | 0.885458 | 427,322.0904 | -12,294.5749 | -- |

"vs equal control" is `J_scratch - J_arm` against the 327,620-step control (J 415,027.5154); "vs the
old control" is the 245,760-step one (J 419,084.7637), kept because the first runs used it. The
difference between the two columns is how much of the advantage was the arm's extra steps.

**A limitation on the comparison, not a note about the tool.** The gate's resolution is not one number:
the first byte a candidate writes appears at 8 passes on A and at 16 on B, and at its own minimum the
candidate's `H` on its own chunk moves the wrong way on B (+0.0061) and only just the right way on A
(-0.0021). The arms therefore do not face the same gate across the two domains: a fixed
`CHUNK_EPOCHS=40` is above both minima, but a candidate that moves a weight is a different size of move
on a text the map was trained on than on one it was not, and the two domains' `J` are comparable only
within that caveat.

### What each arm did

- **Penalty wins on text and lost in program space.** Coverage 0.019: 1.9% of a chunk's positions
  are reweighted, the table is 45 bytes, seven candidates are accepted instead of four, and `H` on B
  is 0.8029 against the baseline's 0.8281: 11,762 bits better than the baseline for 360 bits of
  store. In the program space the same arm died because every one of 256 features was in the first
  reject set; on text there are 1,362 to 1,577 distinct 16-bit windows in 200,000 positions and the
  top 16 cover 25.6%, so the feature discriminates.
- **Patterns loses on text as it lost in program space, by a different mechanism.** Two accepted
  candidates instead of four and `H` on B 0.8606: the injected rows change each candidate enough
  that fewer pay, so the arm buys its object with the model. The loss is in the program term, not
  the search term, and the two are separate lines for exactly this reason.
- **The classifier is a compute object and not a bits object here.** 7 of 12 candidates screened
  (58% of the pricings saved), 8 bytes of store, `H` on B identical to the baseline to six decimals,
  `J` on B 64 bits worse, which is the store and nothing else. It bought zero bits and saved seven
  pricings. Its value is not denominated in `J`.
  **The bug that reads as a better arm**: the first version of this arm *accepted* a screened
  candidate instead of refusing it, which gave 11 accepted, `H` B 0.8716 and a model worse than the
  control. Anyone reimplementing it should know which way the mistake goes: a filter that is asked
  to replace the price must replace the decision, and "nothing was measured" is not "it pays".
- **The delta and the composite lose.** The rank-4 correction writes 128 bytes and buys 2 accepts;
  the composite pays 777 bytes for its archive (one accepted map at 289 bytes, eleven refusals at 16
  bytes, the four parameter sets) and reaches `H` B 0.8832 with 1 accept. Against the sum of the four
  single arms' stores (229 bytes) the composite's 777 is 3.4x, and its `H` is worse than every arm
  but the delta's: the sharing is not real in this space either. The sum of the four `J` values is
  not a fair comparison here because each single arm's `J` carries a whole model's `N·H`; the
  comparison that means something is store against store and `H` against `H`.
- **The bad filter**, the same object with the comparison flipped and the threshold pinned to the
  good classifier's -4.4: 8 candidates screened, **2 of them would have paid**, 2,189.3 bits forgone,
  0 accepted, `J` B 427,322.1, which is 27,517 bits worse than the baseline. Its store is 64 bits, so
  the break-even is `64 / (2189.3/2) = 0.06` dropped payers: a filter that costs 64 bits cannot
  afford to drop even one candidate worth 1,095 bits. The good classifier dropped none that paid;
  that is why it pays, and the bad one is the evidence.

## The tropical bound: the reasoning, because the idea will come back

**The argument, in the order it has to be checked.** (1) A lower bound on `J` is only useful if it is
admissible, and it is only admissible if it bounds `J` itself. (2) `J = N·H + 8V + log2 M`: `H` is a sum
of log-sigmoid losses over positions, `V` is a byte count, `M` is a small integer. (3) A min-plus
relaxation bounds a *minimum over an assignment*; there is no assignment in (2). (4) The only matrix in
the candidate is `W` (16x16), and its tropical determinant is the min-cost perfect matching in `W`, which
is a quantity about `W` and not a term in `J`. (5) Over GF(2) the determinant is identically 1, so even
the matrix-level object is constant there. The failure is at step (3), not at step (4): one can compute
a number, and it will be tight, and it will be about the wrong object.

## What was not done

- The accepted set at the coarser grain: one run at `CHUNK_EPOCHS=16` and one at 40 with the accept
  list printed would measure what the sweep only implies (that the accepts are bought with the 40
  passes). Derived, not measured, in this file.
- The tropical bound. Not built, for the reason above: it is not admissible here, so there is no
  first stage for the two-stage filter to stand on.
