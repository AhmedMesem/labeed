# labeed model line: the measurement log


## 31 December 2026 — the structure law: what it measures, and why it does not enter J

`beta = (mean cycle)^2 / N_eff` was read off the walk the model induces on its own states, at five corpus lengths and
two window lengths. The result that decides its status: `N_eff` grows with the corpus (1.81x at k=4, 2.68x at k=6 over
1.2 M to 9.07 M symbols) while the longest argmax cycle does not grow at all (31 -> 12 at k=4, 18 -> 18 at k=6). The
cycle is a property of the map on a finite commutative field: there is no forgetting, so the walk closes on a short cycle
whose length the map sets and the text does not.

So **beta falls as the corpus grows** (0.0035 -> 0.00054 at k=4, 0.00023 -> 0.000055 at k=6), because its numerator is
fixed and its denominator grows. **beta is a diagnostic and does not enter J.** A number that punishes the model for
reading more data is not a capacity measure, and putting it in J would make the objective prefer ignorance. It is printed
beside H and V in the report and nothing else.

**Rule, and it has now happened twice in one night: a number that looks like a measurement but is a diagnostic.** The
first was `sigma_phi_hat` in `specs/bodies.md`; the second is `beta`. Before any number enters J it has to answer one
question - if the data grows, what does this number do? If the answer is that it falls, it is not a measure of the thing
that grows with the data, and it belongs in the report and not in the objective.

Two directions closed by the same measurement: **no new arm that increases the size of the state.** `N_eff` rose by
1.8x and 2.7x and the deterministic dynamics stayed inside 12 to 19 states, so a larger state buys more distinct
situations and no longer behaviour. The one arm still open is the context, because it changes the map itself rather than
its size.
**Two things a reader needs before the numbers below.** First, the model binary that produced every
number in this log up to 31 December 2026 (`src/bin/rutrix.rs`, with `geom`, `eisen`, `omega`, `state`
and `bpe` beside it) is deleted from the tree in the unification commit: those numbers are no longer
reproducible from the tree, and the code is recoverable from history at `88cea42`. Second, the count
table as it stands is sparse and pays twelve bytes for every occupied cell, so its memory tracks the
number of contexts the text actually holds and not the state space of any encoding laid over it. A
matrix state stored in the same sparse table therefore costs what the exact context table costs, which
is why the two arms of the 31 December encoding comparison read the same `V` and why the encoding showed
no gain there. A fixed-size dense state is a different question and is measured separately.

One running log. Every experiment on the line, oldest to newest, with the exact rule, the printed
number and the verdict. New experiments are appended here; this file is not replaced.

**The segmentation, and which reading a number was measured under.** Every number in this log before
30 December 2026 was read under `SPACEWORD=0`, the older reading in which a space was a word of its own
and 91.8 per cent of the corpus's words came out one character long. The base is `SPACEWORD=1` now, where
the space belongs to the word in front of it and that share is 29.0 per cent. `H` is bits a character in
both readings and the unit does not move, but the value does, because the word is the unit the model is
hierarchical over and cutting the same symbols into different words changes the context a position is read
with. A number quoted from above the line this paragraph draws is a number about the older segmentation.

## Current state

- **Best representation so far:** the epsilon weight on the list, **4458 of 10098 = 0.4415** (ties 10).
  It beats the list baseline 0.4055 by **+0.0359** (362 picks).
- **The weight formula in use:** the state is the ordered list of the words read so far, each word the
  ordered list of its points, a point being `(n, 0, -n, p, 0, -p)` for character number `n` at place
  `p`. A stored point's weight is `SCALE / (1 + |e1-c1| + |e2-c2| + |e3-c3|)`, where `e` is the point's
  e part (the place) and `c` is the e part of the context point, which is the last stored point;
  `SCALE = 1000`. The output is one point, the weighted mean of every stored point divided by the sum
  of the weights. The pick is the candidate whose point set has the smallest symmetric Chamfer
  distance to the output.
- **Settings every number was measured under:** corpus `slice24` sha
  `e5059a340c064bef11f7ac41f14c751a8fba5f7c11defb4bf2b2eb3097dfb694`, 23,900,000 bytes; eval
  `w100k24` sha `ed7693256dbfad8ed6c65b6930d0600dc3d6c5c53253272016e582c06eea0bee`, 100,000 bytes;
  seed 11; 10,098 positions (the count-only entry has 10,097, because the first word has nothing
  before it); chance 0.3333; three-way pick, a pick counts only when it is the strict winner.
- **At full vocabulary scale (entries 20 and 21):** neither shape reaches top-1 among the corpus's
  360,361 words. The epsilon shape's median rank of the true word is **94,678** with the whole context
  (entry 21) and **97,103** with only the last stored point (entry 20); chance is about 180,180, and the
  baseline's median is **189,938**. The signal is real in the rank and too weak for top-1.
- **The counts (entry 22), and the best rank so far:** a plain bigram count puts the true word at
  median rank **1,342** and mean **55,047.2** over the same 179 positions, against the epsilon's
  94,678 / 144,872.8; top-1 is **21 of 179**. Nothing on the line has come near that, and it needs no
  lattice at all: two count tables, 46.5 MB, built in 0.8 s.
- **The epsilon on top of the count (entry 23): nothing added.** All three ways of putting the two
  together lose to the plain count: 12, 13 and 20 top-1 against 21, and medians 1,452, 1,449 and
  17,546 against 1,342. The geometry is a worse tie-breaker than the vocabulary's own order of first
  appearance, even at the 27 positions where no candidate has a count at all (median 76,897 against
  14,253 there).
- **The matrix (entry 24): the bigram in matrix form reproduces the control exactly; the square is
  980,867,506 multiply-adds and is not built in full; the sum leaves 5 positions with no evidence
  instead of the trigram's 123, but loses top-1 (7 against 21) and the median (1,560 against 1,342)
  because the square's entries are on average 30,125.2 times the count's.**
- **The transition matrix over a finite field (entry 25): full rank, so no compression.** On the N
  most frequent words the rank is 493 of 500, 991 of 1,000 and 1,950 of 2,000 over GF(2), and 493, 992
  and 1,959 over GF(7): the rank grows with N at 0.986, 0.991 and 0.975 of it, so it does not flatten.
  The field arithmetic costs the prediction its frequency information: GF(7) top-1 is 9 against the
  count's 21 and its median 2,007 against 1,342. The one useful field result is GF(2) as a filter: the
  parity set holds 876.3 candidates of 360,361, keeps the true word at 42 of 179 positions, and where
  it keeps it the median rank is 5 against the count's 11 on the same positions.
- **The tensor and the softmax (entry 26): the tensor collapses to two numbers and the softmax to one
  candidate.** Every word vector is `(S, 0, -S, P, 0, -P)`, so the vocabulary's 360,361 words take
  only **12,942** distinct `(S, P)` pairs; the 6x6 tensor has 16 non-zero entries and holds nothing
  else. Variant 1's score is exactly `A*S*S + 2*B*S*P + C*P*P` (0 mismatches over 64,504,619 candidate
  scores) and variant 2's is exactly `alpha*S + beta*P`, a plain dot product (0 mismatches). With
  temperature 1 the softmax gives **1.0** candidate a non-zero probability out of 360,361, so its
  order is the vocabulary's own index order. Both variants: top-1 0, median 18,313 by the softmax and
  326,248 by the raw score, against the count's 21 and 1,342.
- **The triangles (entry 27): the collapse is gone and the accuracy is worse than chance.** The fan
  triangulation of the word's polygon gives 1,927,884 triangles over the vocabulary and the score is
  essentially injective: **351,704 distinct scores for 360,361 words**, against the 12,942 classes of
  the summed vector in entry 26. But the ranking is worse than the index: top-1 **0** against the
  count's 21, mean rank **250,015.0** and median rank **261,495** against 55,047.2 and 1,342.
- **The layer stacks (entry 28): one stack beats the median and none beats top-1.** `sum then max then
  sum` gives median **1,154** against 1,342 (188 better), mean **48,425.8** against 55,047.2, top-100
  61 against 60 and top-1000 88 against 87, but top-1 **9** against 21 and top-10 27 against 42. The
  filters are losses: `min then sum` and `product then sum` leave **13.4** survivors of 360,361 and the
  true word survives at only **21 of 179** positions.
- **The row groups (entry 29): the state is fixed size and the groups fill nothing.** M alone is the
  state, 14,828,916 bytes, and it does not grow as the text is read. Cosine between rows over the 3,000
  most frequent words gives 2,992 words with neighbours, 10.0 of them on average. The candidate's group
  (variant A, the ordered one) moves the median the wrong way, **1,902 against 1,342**; the context
  word's group (variant B) moves it to **916**, 426 better, with top-1 22 against 21 and top-1000 92
  against 87. Neither fills any of the **27** positions with no count evidence: **0 of 27** both.
- **The matrix as a function (entry 30): it repeats the failure, it does not change it.** With the cell
  computed from the points alone, `SCALE/(1+chamfer)`, the row of the context word is exactly the direct
  score of entries 19 to 21: top-1 **0**, mean rank **139,128.8**, median rank **104,040** against the
  count's 1,342. The two-step composition improves it to mean **122,877.1** and median **81,989** and
  is still 80 times worse than the count. Cost **0.33 s a position**, and nothing stored beyond the
  vocabulary.
- **The two-layer form (entry 31): the hidden layer does not earn its cost.** At k 64, 256 and 1,024 the
  median rank is **13,478, 3,254 and 1,427** against the plain count's **1,342**: no k beats it, and the
  closest is 85 ranks short. k 1,024 does beat the mean (54,026.4 against 55,047.2) and top-100 (61
  against 60) while losing top-1 by 2 and top-10 by 2. The class row is a superset of the word's own row,
  so no count is lost, only diluted: it carries **16,677.18, 7,696.05 and 4,995.22** times the word's own
  mass, and the positions with no evidence stay at **27** at every k.
- **The frequency correction (entry 32): all three variants are the same ranking and all three lose.**
  Dividing by the candidate's frequency gives top-1 **4** against 21 and median **3,564** against 1,342;
  dividing by both and taking the log give the same six numbers, because the context's diagonal is one
  number per position and the log is monotone. On the halves: the frequent half's median goes from
  **1,163** to **3,368**, and the rare half is **339,635** in both, but it holds only **5** of the 179
  positions, so the split cannot answer the rare-word question.
- **The floor (entry 33): the unigram beats the count everywhere except the head.** Always predicting by
  frequency gives top-1 **4**, top-10 14, top-100 50, top-1000 **96**, mean rank **19,155.6** and median
  **848**; the count gives 21, 42, 60, 87, 55,047.2 and 1,342. So the count wins the head by **17, 28 and
  10 positions** and loses the tail by **9 positions** at top-1000, **3,570 ranks** at the mean and
  **494 ranks** at the median. It beats the floor at only **79 of 179** positions and loses at **98**.
- **The column direction (entry 34): the column loses to the row and to the floor.** The column share with
  one word of context gives top-1 **4** and median **3,564** - it is entry 32's frequency correction,
  because a word's column total is its frequency - against the count's 21 and 1,342 and the floor's 4 and
  848. Two words of context make it worse and cost evidence: **75** positions with none against 27. The
  row share times the column share gives 14 top-1 and median **2,590**, better than either column variant
  and still behind the row and the floor. None of the three fills any of the 27.
- **The slope (entry 35): the slope alone is not a ranking, and multiplied into the count it moves only
  the head.** The slope alone gives top-1 **0** in both windows (the last 10 per cent and the last 1 per
  cent) and never reaches the first thousand, with medians **49,217** and **8,145** against the count's
  1,342. The count times the 10 per cent slope gives top-1 **19**, top-10 **49**, top-100 **63**,
  top-1000 87, mean **55,406.1**, median **1,342**: **7 positions** better than the count at top-10, 3
  at top-100, and 2 worse at top-1. It still loses the tail to the floor, **1,342 against 848** at the
  median and **55,406.1 against 19,155.6** at the mean. The 1 per cent slope is worse than the count
  everywhere (top-1 18, median 4,424).
- **The softmax (entry 36): it beats the count on the held-out half and loses the tail to the floor.**
  Each of the three terms (count, count times slope, the group score of entry 29) is normalised on its
  own into a distribution over the same words and the three are added with weights. Temperature 1 is the
  worst setting - 18/33/49/70, median **14,717**, worse than the count everywhere, because the
  exponential saturates and the sum becomes a vote among three argmaxes. The flattest temperature (T =
  the term's own spread) wins and the ladder degrades monotonically to a median of **29,866** at spread
  over 256. Picked on the 90 odd positions (shift 0, weights 1.2.1) and reported on the 89 even ones:
  **13/25/31/52, mean 41,442.6, median 543** against the count's 13/23/30/49, 43,411.2, 806 - level at
  top-1, better at every other measure - and against the floor's 1/9/30/57, 11,619.6, **333**. So it beat
  the count and lost to the floor, and the tail is still the floor's. The gain comes from putting the
  three terms on one scale, not from the exponential.
- **The confidence (entry 37): it beat neither, and the only setting that does not lose is the count.**
  Confidence is `p - z*sqrt(p(1-p)/n)` with `p` the count over the row total and `z` 1.96 at 95 per cent,
  held as an integer by Newton's square root, so `z = 0` is the count itself. Swept 1.00, 1.64, 1.96,
  2.58 on the 90 odd positions and reported on the 89 even ones: the pick is **z 1.00**, which reproduces
  the count exactly (13/23/30/49, 43,411.2, 806 on the report half). At z 1.96 the full sample is
  18/36/51/71, mean **98,700.0**, median **14,802** against the count's 21/42/60/87, 55,047.2, 1,342 and
  the floor's 4/14/50/96, 19,155.6, 848. The margin is largest where the row is small, so it either
  changes nothing or shuffles the tail, and a word that never followed the context word scores zero and
  outranks every transition seen once. The text: at z 1.96 the three common seeds write the same twenty
  words as the count and the two rare seeds stop at one word; at z 1.00 all five are the count's text.
- **Rank fusion (entry 38): the smaller of the two ranks beats both in the tail and loses both at top-1.**
  The count rank is the row's tail at or above the candidate's count and the frequency rank is its place
  in the corpus; the fused order is the smaller of the two, with no constant and nothing chosen. It gives
  top-1 **3**, top-10 42, top-100 **68**, top-1000 **100**, mean **20,751.6**, median **416** against the
  count's 21/42/60/87, 55,047.2, 1,342 and the floor's 4/14/50/96, 19,155.6, 848. So it is **926 ranks
  better than the count and 432 better than the floor at the median**, level at top-10, and behind both at
  top-1. The frequency rank is the smaller rank at **98** of the 179 positions and supplies the top pick
  at **130**; the count at 79 and 32. Cost 360,361 comparisons and 1,801,805 operations per position (five
  passes over the vocabulary), no division in the loop.
- **The scaling curve (entry 39): not flat, the head grows linearly and the tail as a power law slower
  than the floor's.** Trained on prefixes at 1, 5, 10, 25, 50 and 100 per cent of the corpus words and
  measured on the same 179 positions: top-1 goes 0, 3, 3, 5, 6, 21 and fits `0.000009 * N^1.000` (r2
  0.92), one hit per 111,000 words; the median fraction of the vocabulary goes 1.00018, 0.78478, 0.36215,
  0.17532, 0.08732, 0.00372 and fits `94.44 * N^-0.450` (r2 0.87) against the floor's `979.67 * N^-0.690`
  (r2 0.96). The no-evidence positions fall 123, 92, 73, 64, 54, 27 and the words the prefix lacks fall
  114, 85, 61, 50, 32, 0. The eval is a separate file, not a substring of the corpus, sharing 16 of its
  10,089 ten-word windows. Cost per position is exactly the vocabulary: 2,018 to 360,361.
- **The two regimes (entry 40): the best formulation on the line, and the switch is structural.** A
  candidate in the context word's row (count above zero) is ranked by its count rank, one that is not by
  its frequency rank: no minimum, weight or constant. The true word is in the row at **70** positions and
  out of it at **109**, and there the count is the better rank at 64 of 70 and the worse at 94 of 109.
  Reading (a), one rank per candidate: top-1 **14**, top-10 **45**, top-100 **69**, top-1000 **104**, mean
  **16,122.6**, median **333** - better than the count (21/42/60/87, 55,047.2, 1,342), the floor
  (4/14/50/96, 19,155.6, 848) and the fusion (3/42/68/100, 20,751.6, 416) on every measure but top-1,
  where it is 7 behind the count. Reading (b), out-of-row words strictly below in-row ones: top-1 **22**,
  top-10 45, top-100 69, top-1000 **105**, mean **16,055.2**, median **299** - better than everything on
  every measure, including the count's top-1 by 1. Cost 1,081,083 comparisons and 2,162,166 operations per
  position (six passes), 0.4 s, no division.
- **Three levels (entry 41): the second level decides 0 of the 109, and structurally so.** Level 1 is the
  previous word's row, level 2 the previous two words' row, level 3 the corpus frequency, each entered by
  the same question - is the candidate present at all. The split is **70 / 0 / 109**, and the check finds
  **0** candidates with a two-word count above zero and a one-word count of zero, because a word that
  follows the pair `(a, b)` also follows `b`. So the three-level rule is the two-level rule number for
  number: **22/45/69/105, mean 16,055.2, median 299**, against the count's 21/42/60/87, 55,047.2, 1,342
  and the floor's 4/14/50/96, 19,155.6, 848. The trigram table costs **26,709,232 bytes** (1.8 times the
  bigram matrix) and 0.3 s to build, for nothing. A longer context can re-order what the shorter row
  already has; it cannot fill it.
- **The magnitudes in the count regime (entry 42): the product wins the body and loses the head.** Inside
  the row, candidates are ordered by the row probability times the corpus probability, which is count
  times frequency as an integer. It changes the winner at **66** of 179 positions (36 inside the count
  regime of 70), moving the true word toward it at **45** and away at **19**, and the true word becomes
  the winner at 4 and stops at 6. Ranks: top-1 **20**, top-10 **46**, top-100 **70**, top-1000 **106**,
  mean **16,017.6**, median **333** against the switch's 22/45/69/105, 16,055.2, 299 - better at top-10,
  top-100, top-1000 and the mean, worse at top-1 by 2 and the median by 34 ranks. The switch stays the
  rule; the product is a measured refinement.
- **The loop of base three (entry 43): not another way of writing the count, and a much worse order.**
  The winner changes against the plain count at **147** of the 179 positions for K 1, 152 for K 3, 162 for
  the mirrored order and 179 for the loop without the frequency, and the final `acc` takes at most **336**
  distinct values at a position against **15.7** distinct counts. Ranks: **9/23/43/72**, mean 63,146.7,
  median 6,674 for K 1; 9/17/23/58, 65,686.4, 14,810 for K 3; 4/18/36/66, 63,453.6, 14,806 mirrored;
  0/1/22/53, 67,821.3, 18,312 without the frequency, which is the dictionary floor exactly. Against the
  switch's 22/45/69/105, 16,055.2, 299 and the product's 20/46/70/106, 16,017.6, 333.
- **The class sequence as a tie-break (entry 44): a loss at the head, a gain in the middle.** Inside a
  count block the tie order is the base-three digits of the candidate's frequency, least significant first,
  compared digit by digit. A tie can speak at only **33** of the 179 positions, the true word's count block
  holding one candidate at the median and 9,931 at most; where it speaks it changes the winner at **14**
  positions, moving the true word **12** toward and **2** away. Ranks: switch with the index tie
  **22/45/69/105**, mean 16,055.2, median **299**; switch with the class tie **20/44/68/105**, mean 16,055.9,
  median **258**. The index tie stays.
- **The factorization signature (entry 45): a lossy copy of the count, and blind exactly where a tie is.**
  Primes classified by residue mod 3 with their exponents, as one packed key: the 737 distinct frequencies
  take **116 distinct signatures**, one of them covering **73** counts and another all 70 counts that are a
  single prime congruent to 2 mod 3. At the 179 positions, 70 have a count and take **21** signatures, and the
  medians per signature run from 1 to 141 against the count's 1,342 - but the group is fixed by the count, so
  what moves them is the count. The count holds more than one candidate at **33** positions and at **0** of
  them do two candidates differ in signature, so the factorization cannot order a count tie.
- **The signature over every number (entry 46): it does not generalize.** 1,405 distinct signatures over
  360,361 words from 5,897 distinct word numbers, so about 256 words share a signature. In the **109**
  positions where the count has nothing, the frequency fallback puts the true word at median rank **2,832** and
  in the top 1,000 at 40; the signature puts it at median **329,976** and in the top 1,000 at **0**, moving the
  rank the wrong way at **105 of 109**. Inside the row the signature tie loses too (top-1 20 against 21,
  median 6 against 5). The factorization of the shape is another form of the shape, and the shape has failed
  as a predictor since entry 20.
- **The count as a dual number (entry 47): the epsilon orders the tie block best of the three orders.** At the
  **33** positions with a tie block the winner changes at 14 for the class tie, 9 for the tenth slope and 7 for
  the hundredth. Ranks: index **22/45/69/105**, 16,055.2, median **299**; class 20/44/68/105, 16,055.9, **258**;
  tenth slope 21/45/**71**/105, **16,005.1**, **258**; hundredth slope **23**/**46**/69/105, 16,058.4, 299.
  Direction: the tenth slope moves the true word's rank toward it at **15** positions and away at **8**, the
  class at 12 against 16. The head moves by one position, which is not a verdict on 179; the mean and top-100
  are the solid part.
- **The character level (entry 48): the letters are free and the argmax makes a cycle, not words.** 117
  distinct characters over 13,150,019, the space the most frequent at 2,080,938 and the apostrophe the least at
  1, chance 1 in 117. Count top-1 **240 of 1,109**, top-10 807, mean rank 8.3, median 5; the floor 226/666,
  12.0, 6; the switch identical to the count because the frequency regime decides **0** of the 1,109. The three
  200-character generations all collapse into `الَالَالَا` repeated: **4** tokens, **1** of them a corpus word,
  the single letter `ه`. None of these numbers is comparable with the word numbers.
- **The cleanup (entry 49): the rule is 501 lines, the losing experiments were 3,028.** Three parts left: the
  encoder, the heart (the count matrix and the two-regime rule in one definition) and the decoder, driven by
  `run` and `roundtrip`. 3,529 lines before, 501 after, 86 per cent deleted; 15 tests before, 3 after, one per
  part. The cleaned build reproduces the switch **22/45/69/105**, mean **16,055.2**, median **299** number for
  number, the count 21/42/60/87 and the floor 4/14/50/96 unchanged, the split 70/109 with 27 empty rows, and
  the round trip 2,102,362 of 2,102,362 words.
- **Inside the matrix (entry 50): the count-plus-prediction formula is PMI, and Kneser-Ney is the one that
  moved H.** 360,361 rows, 360,361 columns, 1,235,743 non-zero cells, 253,332 rows with a single cell, median row
  length 1. The count is above independence at 70 of the 179 positions, below at 82, equal at 27. Count plus the
  prediction: **11.8741** bits, top-1 **23**, median 333. Kneser-Ney with D = **0.839025** from the cells seen
  once and twice, continuation counts on the columns: **11.5297** bits, top-1 **21**, top-100 76, median **234**.
  Since `(c·N + R·C)/(2·R·N)` is a monotone function of the same cell as PMI, rewriting a count cannot help;
  only changing the counts (KN), cutting a rank, or removing small-count noise can.
- **The blend, the parts and two words of context (entry 51): the blend cannot help, both halves of Kneser-Ney
  earn their keep, and two words of context beat both numbers at once.** The blend of Kneser-Ney with the
  count-plus-prediction over a grid of eighths is monotone: the least H is the endpoint, **11.5297** at weight 1,
  top-1 21, median 234, and the count's top-1 **23** only comes back at weight 0 where H is **11.8741**. Taking
  Kneser-Ney apart: the same discount with the removed mass given out evenly is **14.0519** bits and median
  **1,342**, so the appearance weighting earns **2.5222** bits; appearance alone with no count is **13.3271** bits
  and top-1 **5**, so the count earns **1.7974** bits and the pick. The chain with two words of context:
  **11.4211** bits, top-1 **23**, median **234** — 0.1086 better than Kneser-Ney and level with the count on the
  pick — at **721,790** operations per position, 720,722 of them the vocabulary pass.
- **The contract and the dimensions (entry 52): each level written as one contract, and the gain per level
  collapses by 13.4 times.** `p(w | c) = M_c^w · q_w ÷ Z` with `M_c^w` the count in the context's row capped by
  the level's discount, `q_w` the prior the level below gives the word, and `Z` the row's total. Level 1:
  **11.5297** bits, top-1 21, median 234, **361,423** operations per position. Level 2: **11.4211**, 23, 234,
  0.1087 better, **721,790**. Level 3: **11.4130**, 23, 234, 0.0081 better, **1,082,151**. The step falls by
  13.4 times per dimension, so everything beyond level 3 together is worth about **0.0088** bits, and each level
  costs one more pass over the vocabulary.
- **Clifford on the plane, and the counter at every order (entry 53): the geometry adds nothing, the counter's
  ceiling is its table cap and not its order.** The plane carries 360,361 words on **12,942** points; the best of
  eight orderings puts the true word at median **29,424** against the count's **140**, as a tie-breaker it changes
  nothing, and as a filter every kept set is worse. The counter: **1.5004 bits a byte = 2.7040 a character at
  order 8**, the best of the ladder; order 10 is worse (1.5602) and order 12 is refused whole because its contexts
  is worse again, and the cap was never the reason: with the table grown to the data's own contexts, order 12 reads
  **1.6873** and order 16 **1.9475** bits a byte.
- **The whole eval, and the cleanup (entries 54 and 55): the word model reads 1.1464 bits a byte on the 6,743
  positions it covers, and the tree is 1,377 lines.** 6,743 of 10,098 eval words measured, 11.3525 bits a word,
  **1.1464** bits a byte at 9.9030 bytes a word, top-1 842, median rank 156 - against the counter's 1.5004, but over
  67 per cent of the words and not over the bytes. The tree: **6,125 lines before, 1,377 after, 4,748 deleted**;
  `counter.rs`, `crawl.rs`, `fetch.rs`, `html.rs` and `train.rs` are gone, and the binary keeps the three parts and
  `matrix`, `kn`, `chain` and `dims`.
- **The whole eval under one rule (entry 56): 1.7914 bits a byte, and the spaces are 0.268 of it.** The two-word
  chain prices 6,743 words at 76,550.2 bits, the frequency 2,024 at 26,560.9, the characters 1,331 at 49,192.5, and
  the 10,097 spaces at **26,831.8** - 179,135.5 bits over 100,000 bytes. Against the counter's 1.5004 on the same
  bytes, the word model is **0.2910 worse**, and the spaces alone are most of the reason.
- **The boundary inside the symbol (entry 57): 1.5277 bits a byte, and the counter is 0.0273 ahead.** The separator
  between two words has exactly two values in this corpus - one space or one newline, one byte each - so it is a
  single bit of information and not a letter: 2,080,937 spaces and 21,424 newlines in the corpus, 10,049 and 48 in
  the eval. Priced from the corpus's counts the eval's 10,097 separators cost **465.9** bits, not 26,831.8, and the
  whole eval is **152,769.3 bits over 100,000 bytes, 1.5277 bits a byte**.
- **The bit as the symbol (entry 58): 1.6893 bits a byte at forty-eight bits of context, and the counter still wins.**
  The same tables priced two ways: the count against independence gives 4.3919 at thirty-two bits and never better than
  4.19, the discounted count gives **2.0232 at 32, 1.7936 at 40, 1.6893 at 48 and 1.8733 at 64**, at 48 operations a
  byte and 175,812,800 bytes of table at forty-eight. Against the counter's 1.5004 with 35,770,669 bytes: **the bit is
  0.1889 worse with 4.9 times the table**.
- **The alphabet of the corpus (entry 59): 117 symbols, 117 points, and not one tie to break.** 117 rows, 3,362
  non-zero cells of 13,689, the densest row 92 cells. The count against independence: **4.3566 bits a character =
  2.4174 a byte**; the discounted count: **4.1711 and 2.3145**, top-1 11,558 of 55,486, median rank 5. The point built
  out of the codes' bits loses no symbol, and **0 of 55,486 positions had a tie holding the true symbol**, so it
  ordered nothing.
- **The round trip on the whole corpus (entry 60): nothing lost.** 117 symbols discovered from 13,150,019
  characters, **2,249,249 characters carrying a combining mark** (17.10 per cent), and the corpus through the encoder
  and back: **23,900,000 bytes in, 23,900,000 bytes out, 0 differences**, 0 points without a character, 0.6 s.
- **The stack of contexts on the symbol (entry 61): every level makes it worse, and the escapes are the bill.** Order
  1: **4.1711 bits a character, 2.3145 a byte**; 2: 6.5131 / 3.6140; 3: 6.9556 / 3.8595; 4: **7.6009 / 4.2176**. At order
  4 the escapes alone are **157,914 bits, 2.85 bits a character**, and a hit at level 2 costs 5.68 bits against level
  1's 3.90. The best the stack reaches is the one-level 4.1711, against the counter's 1.5004 a byte (2.7045 a
  character at 1.8022 bytes a character).
- **The tree after the cut (entry 62): 772 lines, and the encoder, the heart and the decoder.** 2,081 lines before,
  772 after, 1,309 deleted: `matrix`, `kn`, `dims`, `chain`, `full`, `bits`, `alphabet`, the old `roundtrip` and the
  old default `run` are gone with their helpers. Two commands are left, `symbols_roundtrip` and `stack`, and the round
  trip through the encoder and the decoder that stay still reads **23,900,000 bytes in, 23,900,000 out, 0 differences**.
- **The depth priced by the discount (entry 63): every level down to four pays, and four is the end.** Bits a
  character / a byte: depth 1 4.1711 / 2.3145; 2 3.3911 / 1.8817; 3 2.8508 / 1.5818; **4 2.7213 / 1.5100**; 5 2.8591 /
  1.5865. Table 21,373,344 bytes at four against the counter's 35,770,669. On J = H·N + 8·V over 100,000 bytes:
  **171,137,752** against the counter's 286,315,392. The escape ratio n_d/n_t against n_d/(2·n_t) is worth 0.18 and
  0.40 bits a character at depths two and three, and neither comes near the discount.
- **The model is the depth, and the tail is where the last bits sit (entry 64).** `depth` is the default command and
  the only model in the tree: `stack` and `alphabet` are out and the binary is **509 lines**. The ten worst positions at
  depth 4 cost **199.3 bits of 150,987.7**, 0.13 per cent, and all ten are symbols their row never held - `]`, `[`,
  `*`, `!`, `/` - with the row's discount giving them only a thin share of its backoff. The gap to the counter is
  **947.7 bits** (0.0171 bits a character, 0.0095 a byte), and the ten worst are 21 per cent of it; pricing them at the
  counter's average would save 172.3 bits, **18.2 per cent**, so 81.8 per cent of the gap is spread over the body.
- **The stream (entry 65): one pass, predict then update, and the state is the model.** On the eval: order 1 3.9611
  bits a character / 2.1979 a byte with 18,468 bytes of state, order 2 3.6976 / 2.0517 with 240,748, order 4 **3.6305 /
  2.0145 with 1,839,008**. On the corpus, order 4: **2.5600 bits a character, 1.4086 a byte, 33,664,419.9 bits, state
  65,771,260 bytes** (5.00 bytes a symbol), 13,150,019 symbols, 117 discovered, 6.7 s.
- **SIMD on the batch jobs (entry 66): one kernel wins, one barely, one loses, the pass does not move.** AVX2 and
  AVX-512 by run time detection, no crates, plain fallback, and every number identical. The values of a row and the top
  one: **1.738 -> 1.338 ns a value, 1.30 times**. The sum of a batch: 0.2 -> 0.1 ns, 1.20 times. The histogram at 117
  bins: **1.3 -> 23.9 ns a symbol, 0.06 times, slower**. End to end the depth command is 2.906 s plain against 2.915 s
  vectorised, with 4.1711 / 3.3911 / 2.8508 / 2.7213 bits a character unchanged.
- **The rows as a direct array (entry 67): 2.04 times at depth three, and the memory goes the other way.** Same numbers
  at every depth, exactly: 4.1711 / 3.3911 / 2.8501 / 2.7173 bits a character. Positions a second, array against hash:
  **906,496 against 561,816 at one (1.61 times), 765,925 against 427,203 at two (1.79), 802,582 against 394,086 at
  three (2.04)**, and depth four keeps the hash because its array needs **2,998,219,536 bytes**. Memory, array against
  hash: 42,216 against 42,684, 842,796 against 691,012, **29,610,744 against 5,024,556**. Two bugs found and fixed on
  the way, and the depth numbers corrected: **depth 3 is 2.8501 not 2.8508, and depth 4 is 2.7173 not 2.7213**. On J,
  depth three by the hash is the best: **40,354,598 against depth four's 160,511,036**.
- **The compact index (entry 68): the array's speed at the hash's memory.** Same numbers exactly, 4.1711 / 3.3911 /
  2.8501 / 2.7173 bits a character. Memory compact against hash: 41,772 against 42,684, 665,940 against 691,012,
  **4,821,436 against 5,024,556**, and depth four **42,275,980 against 20,045,032**. Speed compact against hash:
  **910,978 against 602,208 (1.51 times), 780,547 against 440,068 (1.77), 810,653 against 396,487 (2.04), and depth
  four 862,902 against 266,279 (3.24)**. On J, depth three compact is **38,729,638**.
- **Six numbers for a symbol (entry 69): the point and its dual, 117 distinct, nothing lost.** 117 symbols give **117
  distinct six number points and 0 collisions**, both triples summing to zero on every one; the corpus round trip is
  **23,900,000 bytes in, 23,900,000 out, 0 differences**, and the model at depth three is unchanged at **2.8501 bits a
  character and 1.5815 a byte**, because the point is not in the price path.
- **The point in the price (entry 70): the data picks weight zero.** The count's distribution mixed with the distance
  between the candidate's point and the point of the symbol before, the weight fitted on the corpus: 2.5181 at 0,
  2.6550 at 1/8, 2.8216 at 1/4, 3.0201 at 3/8, 3.2609 at 1/2, 3.5643 at 5/8, 3.9729 at 3/4, 4.6054 at 7/8, 6.3768 at 1.
  The least is the endpoint, **weight 0**, and the eval then reads the model's own **2.8501 bits a character and 1.5815 a
  byte**. The point stays a tie-breaker and nothing more.
- **No division in the model (entry 73), and the representation split so the dual is not zero.** The price of a row is an
  integer weight `(count·q - p)·N + p·D·f` over a common denominator, the discount is kept as a fraction (265/551,
  9283/18513, 108344/196224), and the price is the logarithm of the denominator minus the logarithm of the weight. The
  numbers did not move: **4.1711 / 3.3911 / 2.8501 bits a character**, top-1 11,558 / 18,934 / 24,665, medians 5 / 3 / 2.
  The six numbers are cut out of the code's bits: the point takes the low nine, the dual the twelve above them plus their
  ones, **117 distinct points, 0 collisions**, and the round trip **23,900,000 in, 23,900,000 out, 0 differences**.
- **Repo state:** `main` at `334b6838` when this entry was written, which carries entries 50 to 115; entry 116's patch is
  against it. Every experiment leaves as a patch against the main it was
  measured on, and the tree is returned to it. No branches are kept.
- **The log domain (entry 75): no table, no division, and the cost is speed.** `ln2` from `2·atanh(1/3)` in 6 terms
  (Q24 11,629,072, relative error 6.85e-7), `ln(1+y)` 160 terms at y=1 and 19 at y=1/2, the exp series 35 terms at -ln2,
  the price an exponent in 4,096 fractional bits. Depth three reads **2.8503 bits a character, 1.5816 a byte, top-1
  24,665 of 55,484, median 2**, against the exact 2.8501 / 1.5815 / 24,665 / 2; the rank moved at **16 of 55,419
  positions**, the largest distance 0.0246 bits. The speed is the price: **24,452 positions a second against 810,653**,
  thirty three times slower, because the series runs per candidate and not per row.

### 51. The blend, the discount and the backoff, and two words of context
Rule: stated before measuring, all three on the same 179 positions, the same slice, eval and seed as entry 50.
The **blend** is `P = w·KN + (1-w)·(c·N + R·C)/(2·R·N)` with `w` on a grid of eighths from 0 to 1, ranked by the
blended probability with ties by the vocabulary's index, and the weight is fitted where it is measured, which is
stated rather than hidden. The **parts** are the same discount with the removed mass given out evenly over the
vocabulary instead of by appearance, and appearance alone with the row's counts ignored. The **chain** is
Kneser-Ney with two words of context: the row of the pair, discounting by a second `D` measured on the pair's own
cells, backing off into the one-word row, which itself backs off to the appearance share.
Number: the grid, as weight, bits, top-1, median - 0: **11.8741**, **23**, 333; 1/8: 11.8006, 22, 322; 1/4:
11.7373, 22, 302; 3/8: 11.6827, 22, 286; 1/2: 11.6360, 22, **268**; 5/8: 11.5967, 21, 270; 3/4: 11.5651, 21,
263; 7/8: 11.5420, 21, 244; 1: **11.5297**, 21, **234**. The least H on the grid is the endpoint, 11.5297 at
weight 1. The parts: Kneser-Ney **11.5297**, 21, 234; discount with an even backoff **14.0519**, 21, **1,342**;
appearance only **13.3271**, **5**, 684. The chain: 1,235,742 two-word rows, 1,669,327 non-zero cells from
2,102,360 positions, 1,536,052 cells seen once and 81,856 seen twice, so the two-word discount is 1,536,052 over
1,699,764 = **0.903685**, and the two-word continuation total is 1,669,327; one word of context gives **11.5297**,
21, 234 on the same positions and two words give **11.4211**, **23**, **234**. Cost: **721,790** operations per
position, the pair row's cells plus the one-word row's cells plus two passes over the vocabulary, of which
720,722 are the vocabulary passes; the rows themselves add about 1,068 cells.
Verdict: **the blend is dead and the reason is structural.** Kneser-Ney and the count-plus-prediction are two
functions of the same cell, so every blend of them is a monotone path between the two ends of the grid: the
least H sits on the boundary at pure Kneser-Ney, and the count's pick of 23 only returns where the count is the
whole distribution, at 11.8741. The middle of the grid is not a better model, it is a worse one that keeps the
count's pick down to 22. **Kneser-Ney's gain is not the discount**: with the removed mass spread evenly the
number falls to 14.0519 and the median to 1,342, so what carries it is giving the mass back by how many rows a
word appears in - 2.5222 bits - and the count underneath that is worth 1.7974 bits and the pick. **Two words of
context is the first thing on the line to beat both numbers at once**: 11.4211 against 11.5297 with top-1 23
against 21 and the median unchanged at 234, so the sharper pair distribution buys the head and the body without
costing either. Its price is the second level of counting: 1,235,742 rows and 1,669,327 cells on top of the
1,235,743 cells of the one-word matrix, and the vocabulary pass that dominates the 721,790 operations per
position.

### 52. The contract at each level, and the gain of each dimension
Rule: stated before measuring. The model is one contract, and a level is one instance of it:
`p(w | c) = M_c^w · q_w ÷ Z`, where `M_c^w` is the weight the context's row gives the word - its count in the
row, capped from below at zero by that level's discount - plus the share of the mass the cap removes, that share
being the discount times the row's cell count over the row's total, times the prior `q_w` the level below gives
the word; and `Z` is the row's total, which is what makes the weights sum to one over the vocabulary. Level one's
prior is the word's appearance share of the corpus's cells, so the chain is: appearance, then the row of the word
before, then the row of the two words before, then the row of the three. Each level's discount is measured on
that level's own cells, once over once plus twice twice. Each level is written as its own call in the code, so
adding a word of context adds one row and one call and nothing else. Same slice, eval, seed and the 179
positions, on `09017ca`.
Number: the levels - **level 1**: 360,361 rows, 1,235,743 cells, 1,048,621 seen once and 100,594 seen twice,
discount **0.839025**, giving **11.5297** bits, top-1 **21**, median rank **234**, at **361,423** operations per
position. **Level 2**: 1,235,742 rows, 1,669,327 cells, 1,536,052 seen once and 81,856 seen twice, discount
**0.903685**, giving **11.4211** bits, top-1 **23**, median **234**, at **721,790** operations. **Level 3**:
1,669,326 rows, 1,831,675 cells, 1,735,098 seen once and 61,829 seen twice, discount **0.933473**, giving
**11.4130** bits, top-1 **23**, median **234**, at **1,082,151** operations. The steps: **0.1087** bits for the
second word, **0.0081** for the third, a factor of **13.4** between them. The three levels hold 4,736,745 cells.
Verdict: **the dimensions are exhausted.** The second word is worth 0.1087 bits and the third 0.0081, so at the
same ratio the fourth is about 0.0006 and the fifth about 0.00005, and every dimension after the third together
is worth about **0.0088** bits - less than a hundredth of a bit per word. The cost does not fall with it: each
level adds a pass over the whole vocabulary, 360,361 operations, plus its row, so the price per level stays flat
or doubles while the gain divides by thirteen. On `J = H·N + 8·V` this is decisive: the corpus is 23,900,000
bytes over 2,102,362 words, 11.37 bytes a word, so the third level's 0.0081 bits is 0.000712 bits a byte and
17,020 bits over the corpus, 2,128 bytes, against 1,831,675 cells of table - 7,326,700 bytes even at four bytes
a cell. The second level: 0.00956 bits a byte, 228,500 bits, 28,562 bytes, against 1,669,327 cells. **Each added
dimension raises J, and only the first level pays for itself.** The two-word number is the same 11.4211 that
entry 51's chain printed from a different construction of the same table, which is the check that the contract
and the chain agree.

## Entries

### 1. The list (baseline)
Rule: the state is the ordered list of the words read so far, each the ordered list of its points. The
layer gives back the last word's points, the decoder reads them as a word, and the three candidates
are scored by the symmetric Chamfer distance on the lattice; the smallest wins.
Number: **4095 of 10098 = 0.4055**; 18,879 of 89,905 characters right, 8,767 of 10,098 outputs are
corpus words, 4,467 distinct outputs, state 20,196 words at the end.
Verdict: the strongest simple shape of the early line, and the reference every later weight is
compared against.
Note: re-measured inside the weights build it prints 4096 of 10098 = 0.4056 (ties 26). One pick
apart from the recorded 4095, a tie-counting difference; both numbers are shown rather than one
being corrected away.

### 2. Closed form from counts
Rule: the score comes from counts in closed form, the geometry half from the point positions, the
statistics half from the letter counts; 340,448 parameter bytes, nothing fitted.
Number: geometry **4185 of 10098 = 0.4144**; statistics 2447 = 0.2423; both 3664 = 0.3628.
Verdict: the geometry half alone beats the list (+0.0089); the statistics half alone collapses to
0.2423, and putting both together is worse than geometry alone.

### 3. Union
Rule: the layer's output is the union of the stored words' point sets.
Number: **3051 of 10098 = 0.3021**, 503 points in the output.
Verdict: lost to the list by 0.1034.

### 4. Chain
Rule: each word chained to the one before it by the ring, the output a single chained point.
Number: **532 of 10098 = 0.0527**; its own control 341 = 0.0338; ties 8510 of 9074.
Verdict: lost by 0.3528, the worst shape on the line.

### 5. Mod 3
Rule: the coordinates reduced modulo three, three distinct values.
Number: **1091 of 10098 = 0.1080**; ties 3300; 3512 zero-last positions.
Verdict: lost by 0.2975.

### 6. Repeated passes
Rule: the reading itself repeated; a pass reads the list, its outputs join the list, and the next pass
starts from the state the one before left. Nothing weighted, nothing repeated by hand.
Number: pass 1 **4095 = 0.4055**, pass 2 4097 = 0.4057, pass 4 **4120 = 0.4080**, pass 8 4115 =
0.4075; state 20,196 words at the end of pass 1 and 161,568 at the end of pass 8; 0.58 s.
Verdict: +25 picks at pass 4 (0.4055 to 0.4080), then it stops and slips back at pass 8, while the
state doubles every pass.

### 7. The product of two word points
Rule: a word's point is its letters' points composed in the ring, and the output is the set of ring
products of each earlier word's point with the point of the word just read.
Number: **3339 of 10098 = 0.3307**, ties 7; 21 of 89,905 characters right; the products overflow the
integers (largest coordinate 9223371826541047496, 35,568,823 of 14,689,909 product coordinates past
2^62).
Verdict: lost by 0.0748, and the arithmetic does not fit: products of word points leave the integers.

### 8. The sum point, products, nearest symbol
Rule: a word's point is the sum of its letters' numbers; the output is the set of products with the
word just read; the decode takes the nearest symbol rather than an exact match.
Number: **3935 of 10098 = 0.3897**, ties 11; 4 of 45,391 characters right; 0 distances wrapped.
Verdict: lost to the list by 0.0158; the products fit once the point is a sum, but they still do not
read.

### 9. Mix, sum point
Rule: the weight between the last two words is the proportion of their shared letters to their union,
and the output is the mix of their two points by that weight, summed in the ring and divided by the
union.
Number: **4049 of 10098 = 0.4010**, ties 15; output value 7131.4 on average, 24,050 at its largest;
largest weighted coordinate 397,294; first 12 positions read as `௄ᰁ౫ኈಋṐᣨಏ∴✰Ⴍ⏎`.
Verdict: lost to the list by 0.0045; the values sit inside the character range but the characters are
not text.

### 10. Mix, average point
Rule: the same mix, with a word's point the average of its letters' numbers.
Number: **3843 of 10098 = 0.3806**, ties 430; output value 1687.4 on average, 8,230 at its largest;
first 12 positions read as `غظصحمطغهطؼكغ`.
Verdict: lost by 0.0249; the characters are Arabic now, but the average collapses many words onto one
point, which is where the 430 ties come from.

### 11. Count only
Rule: the pick alone, by how many times the previous word was followed by each candidate in the
training part.
Number: **3268 of 10097 = 0.3237**; 5,893 of 10,097 positions have all three counts at zero; 5,970 tie
at the top; 1,330 previous words never appear in the training text.
Verdict: lost by 0.0818 and below chance; the co-occurrence carries no signal at this granularity.

### 12. Frequency divided attention
Rule: every earlier word weighs its training frequency over the sum of the earlier frequencies, the
output the weighted sum of their points divided by that sum.
Number: **2837 of 10098 = 0.2809**, ties 213; output value 2411.0 on average; first 12 positions read
as `غعصصقققككككك`.
Verdict: lost by 0.1246; the high-frequency words take the whole weight and the output stops moving.

### 13. Raw frequency sum
Rule: the same frequencies with no division and no normalisation, the output the plain weighted sum.
Number: **2941 of 10098 = 0.2912**, ties 207; output value 37,183,157,671.9 on average; 14,692 of
30,294 distances wrapped.
Verdict: lost by 0.1143; without the division the output leaves the character range.

### 14. The 3n+1 prefix
Rule: every number's 3n+1 trajectory to one, one bit a step, gives it an address; a candidate is scored
by the prefix each of its characters' addresses shares with the closest address in the previous word.
Number: **3151 of 10098 = 0.3120**, ties 158; 117 distinct character numbers, shortest trajectory 5
steps, average 58.1, longest 166, largest number reached 250,504, 117 distinct addresses of 117.
Verdict: lost by 0.0935; the addresses are clean but they do not pick the word.

### 15. The real softmax
Rule: every earlier word weighs exp of the proportion of shared letters over the sum of exp, with exp
from the truncated series `1 + x + ... + x^10/10!` (10 terms, at most 2.73e-8 of the weight left at
proportion 1, weights scaled by 1e9).
Number: **3118 of 10098 = 0.3088**, ties 222; output value 1647.7 on average; first 12 positions read
as `غعضزػطعؼعغؽغ`.
Verdict: lost by 0.0967; no overflow anywhere, and still short of the plain list.

### 16. 3n+1 node frequencies, depths 4, 8, 12, 16
Rule: a node is a prefix of an address and its frequency is the character occurrences of the training
text under it; a word's weight is the sum over its characters of their nodes' frequencies.
Number: depth 4: 8 nodes, largest 2,726,595 occurrences, **2941 of 10098 = 0.2912**, ties 207;
depth 8: 47 nodes, largest 2,080,938, 2941 = 0.2912; depth 12: 91 nodes, 2941 = 0.2912; depth 16: 112
nodes, 2941 = 0.2912. One position of 10,098 has no weight at all; 1.1 s.
Verdict: lost by 0.1143, and the depth changes nothing at all: all four give the same 2941, because
the ordering follows the output's direction, which does not move between depths.

### 17. 3n+1 tree distance as the weight
Rule: two numbers meet at the first node their paths share; `d` is the steps from each to it. The
weight of a context word is a function of `d` against the number of the word just read, the output the
weighted sum of the context points divided by the sum of the weights.
Number: 202 distinct word numbers, 20,301 pairs, shortest `d` 3, longest 336, mean 104.01, **0 pairs
never meet**. Pick: `1/(1+d)` **3464 = 0.3430** (ties 373); `1/(1+d^2)` 3726 = 0.3690 (468); `2^-d`
**3745 = 0.3709** (461); control, smallest total distance unweighted, 3355 = 0.3322 (148); the
nearest-number diagnostic 3724 = 0.3688 (451). 892,818,026 steps walked, 15,157 nodes cached.
Verdict: the sharp weight lost to the list by 0.0346, and nearly all of its gain over chance is the
one-line nearest-number rule (0.3688), which needs no tree at all.
Note: the first build of this measured the weight against the word being picked, which leaked the
answer (the diagnostic printed 1.0000 and exposed it); the numbers above are from the fixed build,
where the weight is measured against the word just read.

### 18. Lattice weight on the list
Rule: every stored point weighs `1/(1+norm)` where norm is the lattice distance from it to the context
point, the context being the last stored point; the output is the weighted mean of the stored points.
Number: `1/(1+norm)` **4061 of 10098 = 0.4022** (ties 13), `1/(1+norm^2)` **4072 = 0.4032** (ties 17);
the baseline in the same build 4096 = 0.4056 (ties 26); 4,359,306 norms walked.
Verdict: both lost, by 0.0034 and 0.0024; sharpening closed part of the gap and not all of it.

### 19. Epsilon weight on the list
Rule: the agreement rule, stated before measuring: a point's epsilon is its e part, the context is the
last stored point, the agreement distance is `|e1-c1| + |e2-c2| + |e3-c3|` on the e parts, and the
weight is `1/(1 + agreement distance)`; the output is the weighted mean of the stored points divided by
the sum of the weights.
Number: **4458 of 10098 = 0.4415**, ties 10; the baseline in the same build 4096 = 0.4056; the output
lands in the Arabic block at 10,070 of 10,098 positions and is a character the corpus holds at 6,059;
one position of 10,098 has no output at all.
Verdict: **won by 0.0359 over the list baseline**, the first weight on the line that does; the epsilon
(place in the word) carries signal the older shapes did not use.

### 20. The whole vocabulary, and the rank of the true word
Rule: the candidates are every distinct word of the corpus, 360,361 of them, scored at every sampled
position (every 50th position from the first, 180 positions); the rank of the true word is counted with
ties going against it.
Number: baseline, 179 rankable positions: top-1 **0**, top-10 0, top-100 2, top-1000 5, mean rank
184,992.1, median rank **189,938**. Epsilon, the same 179: top-1 **0**, top-10 0, top-100 0, top-1000
0, mean rank **148,251.4**, median rank **97,103**. 22 of the 180 sampled positions have a true word
that is not in the vocabulary at all. Cost 258,018,118 candidate scores in 78.5 s, with the 360,361
candidate point sets built in 0.1 s; about 0.44 s a position.
Verdict: the 0.4415 three-way win does not survive as top-1 (0 for both), but the epsilon does carry
signal in the rank: its median 97,103 beats chance (about 180,180) while the baseline's 189,938 is
worse than chance.

### 21. The epsilon weight over the whole context
Rule: stated before measuring. The agreement of a stored point with the whole context is the mean, over
every context point counted with how often it is stored, of the epsilon distance
`|e1-c1| + |e2-c2| + |e3-c3|` on the e parts; the weight is `1/(1+agreement)`, and the output is the
weighted mean of the stored points divided by the sum of the weights. The mean rather than the plain
sum because the sum grows with the context, so a fixed scale would mean a different weight at every
position; the mean keeps the weight's scale fixed, so the same weight means the same thing at position
ten and at position ten thousand.
Number: 179 rankable positions out of the 180 sampled (every 50th position, as in entry 20): top-1
**0**, top-10 0, top-100 0, top-1000 0, mean rank **144,872.8**, median rank **94,678**. The baseline
in the same run, unchanged: median 189,938, mean 184,992.1. Cost 258,018,118 candidate scores and
34,500,002 agreements over the 180 positions in 75.6 s.
Verdict: the whole context is very slightly better than the single neighbour (median 94,678 against
97,103, mean 144,872.8 against 148,251.4) and still nowhere near top-1; the gain is 2,425 ranks out of
a vocabulary of 360,361.

### 22. Plain counts: bigram, trigram, and the mixed one
Rule: stated before measuring. The vocabulary is every distinct word of the corpus, 360,361 of them,
indexed. A bigram count is how often word `b` follows word `a` in the corpus; a trigram count is how
often `c` follows the pair `(a, b)`. A candidate at a position is scored by its bigram count after the
word before the position, by its trigram count after the two words before it, or, for the mixed
variant, by the trigram when the two words before the position were seen together in the corpus at
least once and by the bigram at every position where they were not. So the fallback rule is: the
trigram is used exactly when its context, the pair `(a, b)`, has a count of one or more, and the
bigram is used at every position where that pair has no evidence at all. Ties are broken by the
candidate's index in the vocabulary, so the rank of the true word is counted with ties going against
it. The same sample as entries 20 and 21: every 50th position from the first, the first position
excluded because it has no word before it, 179 positions with the true word in the vocabulary, 22 more
where it is not.
Number: **bigram** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank **55,047.2**,
median rank **1,342**, 27 of 179 positions with no evidence at all. **Trigram** top-1 **16**, top-10
21, top-100 40, top-1000 65, mean rank **62,662.6**, median rank **14,806**, 123 of 179 positions with
no evidence at all. **Mixed** top-1 **25**, top-10 42, top-100 59, top-1000 83, mean rank **56,312.3**,
median rank **2,276**, 27 of 179 positions with no evidence; the trigram had evidence and was used at
56 of the 179 positions, the bigram at the other 123. Chance is 1 in 360,361. Cost: 322,523,095 count
lookups over the 179 positions in 10.6 s, including 0.8 s to build the counts; the count tables are
1,235,743 bigram entries and 1,669,327 trigram entries, about 19.8 MB and 26.7 MB at a u64 or
`(u32, u32, u32)` key with a u32 count, 46.5 MB in all.
Verdict: the counts beat both epsilon runs by a wide margin and they are the best rank on the line.
The bigram's median 1,342 is **95,761 ranks better than the single-neighbour epsilon's 97,103** and
**93,336 better than the whole-context epsilon's 94,678**; its mean 55,047.2 is **89,825.6 below the
whole-context mean of 144,872.8**. It is also the first shape on the line with a top-1 that is not
zero: 21 of 179, against 0 for both epsilon runs. The trigram is worse than the bigram on every
number, and it has no evidence at 123 of the 179 positions, which is why it cannot stand alone. The
mixed variant is the best of the three on top-1 (25) and worse than the plain bigram on the median
(2,276 against 1,342), the mean (56,312.3 against 55,047.2), top-100 (59 against 60) and top-1000 (83
against 87): using the trigram where it has evidence wins four more top-1 hits and costs the tail.
Note: the first build of the mixed variant compared the total count mass the two tables carry at the
position, and the trigram can never win that comparison, because the bigram's mass counts every
occurrence of the previous word and the trigram's only the occurrences with the same word before it;
that build printed numbers identical to the bigram's to the last digit and was replaced by the rule
above before anything was recorded.

### 23. The epsilon weight on top of the count
Rule: stated before measuring. The count is the bigram of entry 22: how often a candidate follows the
word before the position in the corpus. The geometry is the epsilon weight of entries 19 to 21, which
gives one point, the weighted mean of every stored point divided by the sum of the weights, with the
weight `SCALE/(1+agreement)` and `SCALE = 1000`; the agreement is either the distance on the e parts
to the last stored point alone (variant 1) or the mean over every context point counted with how often
it is stored (variant 2), and a candidate's epsilon distance is the symmetric Chamfer distance on the
lattice between that one point and the candidate's own point set. Variant 1 scores a candidate by its
count divided by one plus the single-neighbour distance, variant 2 by its count divided by one plus
the full-context distance; both are kept as fractions and compared exactly by cross multiplication,
`c*(1+d_true)` against `c_true*(1+d)`, so no division and no rounding enters the comparison. Variant 3
orders the candidates by the count first and by the full-context epsilon distance when the counts are
equal, and where no candidate has a count at all the epsilon decides alone, which is the same rule
with the count constant. Ties that survive both keys go to the smaller vocabulary index. The control
is the count alone with the vocabulary's own order breaking its ties, which is entry 22's rule. Same
sample as entries 20 to 22: every 50th position from the first, the first position excluded, 179
positions with the true word in the vocabulary, 22 more where it is not.
Number: **variant 1** top-1 **12 of 179**, top-10 35, top-100 55, top-1000 86, mean rank **55,050.2**,
median rank **1,452**. **Variant 2** top-1 **13**, top-10 37, top-100 53, top-1000 86, mean rank
**55,026.4**, median rank **1,449**. **Variant 3** top-1 **20**, top-10 43, top-100 56, top-1000 67,
mean rank **59,870.3**, median rank **17,546**. **Control, the count alone** top-1 **21**, top-10 42,
top-100 60, top-1000 87, mean rank **55,047.2**, median rank **1,342**. Chance 1 in 360,361. Where
variant 3's top-1 comes from: the count alone put the true word first at 19 positions, the count tied
and the epsilon broke the tie in its favour at 1, and the epsilon picked with no count evidence at all
at 0. At the 27 positions where no candidate has a count, the full-context epsilon alone gives top-1
0, top-10 0, top-100 0, top-1000 0, mean rank **113,531.6**, median rank **76,897**, and the
vocabulary's own order there gives top-1 0, top-10 0, top-100 1, top-1000 7, mean rank **54,258.1**,
median rank **14,253**. Cost: 129,009,238 candidate scores and 34,577,536 agreements over the 179
positions in 17.8 s, with the 1,235,743 bigram entries built in 0.3 s.
Verdict: **the epsilon adds nothing on top of the count, and all three variants lose.** Variant 1 is 9
top-1 short of 21 and 110 ranks worse at the median; variant 2 is 8 short and 107 worse at the median
while being 20.8 better in the mean; variant 3 is 1 short of 21, one better at top-10, 4 worse at
top-100 and **20 worse at top-1000**, with a median **16,204 ranks worse**. The reading of variant 3,
which is the one that mattered: the count leaves 27 positions empty and many low-count ties, and that
is exactly where the geometry was supposed to help, and it does not. Where the count ties, ordering by
the epsilon is worse than ordering by the vocabulary's own index, and at the 27 empty positions the
epsilon's median 76,897 is 62,644 ranks worse than the index's 14,253. The reason is that the index is
not arbitrary: it is the order of first appearance in the corpus, so frequent words sit early, which
is a real signal the geometry does not have.

### 24. The transition matrix, and the square
Rule: stated before measuring. M is the transition matrix over the corpus's whole vocabulary: `M[i][j]`
is the number of times word `j` came after word `i`, kept sparse, one entry per pair the corpus holds.
The context is one-hot, so `p = M x e(t-1)` is row `t-1` of M and `p = M^2 x e(t-2)` is row `t-2` of
the square; the third shape is their plain sum with equal weight and no fallback anywhere. The
candidates are ordered by `p`, the larger first, and a tie goes to the smaller vocabulary index. Same
sample as entries 20 to 23: every 50th position from the first, the first position excluded, 179
positions with the true word in the vocabulary, 22 more where it is not.
Number: **M x e(t-1)** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank **55,047.2**,
median rank **1,342**, 27 of 179 positions with no evidence at all, which is **exactly the control of
entries 22 and 23, number for number**: the bigram in matrix form is the bigram, and the build is
right. **M^2 x e(t-2)** top-1 **3**, top-10 21, top-100 44, top-1000 77, mean rank **45,567.6**, median
rank **2,182**, 21 positions with no evidence. **M x e(t-1) + M^2 x e(t-2)** top-1 **7**, top-10 27,
top-100 52, top-1000 86, mean rank **42,083.3**, median rank **1,560**, **5 positions with no evidence
at all against the trigram's 123**. M: 1,235,743 non-zero entries, 14,828,916 bytes at a u32 column
with a u32 count, 0.4 s. The square: **not built in full**. Its build passed the cap of 25,000,000
non-zero entries at row 1,440, with 25,010,496 entries and 34,299,086 multiply-adds spent in 1.1 s;
the whole multiply is **980,867,506 multiply-adds**, counted without building it, so M^2 has at most
980,867,506 non-zero entries (about 11.8 GB at 12 bytes an entry) and at least 25,010,496. The sample
reads 142 distinct rows of M^2, 5,481,294 non-zero entries and 8,507,518 multiply-adds to build those
rows, 0.45 s. Equal weight is not equal influence: at 149 of the 179 positions the largest entry of the
M^2 row is larger than the largest entry of the M row, and over the 136 positions where both rows carry
something the mean of the largest square entry over the largest M entry is **30,125.2**. Cost:
193,513,857 comparisons over the 179 positions in 2.0 s.
Verdict: the matrix form is exact and the square is the wrong shape. Variant 2 is 18 top-1 short of 21
and 840 ranks worse at the median, better only in the mean (45,567.6 against 55,047.2). Variant 3 is 14
top-1 short, 15 short at top-10, 8 short at top-100, 1 short at top-1000, and 218 ranks worse at the
median, while being 12,963.9 better in the mean and leaving **5 empty positions against the trigram's
123** and the count's 27. So the addition does carry the longer context where the trigram had nothing,
and it pays for that by drowning the count: the square's entries are products of counts, 30,125.2 times
the count's on average, so an equal-weight sum is the square with a little of M in it. The square is
also 793 times the size of M in multiply-adds, so it is not a cheaper way to hold the same knowledge.

### 25. The transition matrix over GF(2) and GF(7)
Rule: stated before measuring. M is the transition matrix of entry 24: `M[i][j]` is the number of times
word `j` came after word `i`, kept sparse. The rank is the rank of the square submatrix over the N most
frequent words, over GF(2) with each entry reduced mod 2 and over GF(7) with each entry reduced mod 7,
by Gaussian elimination; the null space dimension is `N - rank`. The field prediction reads row `t-1` of
M modulo the field's prime and orders the candidates by that residue, the larger first, a tie going to
the smaller vocabulary index. Over GF(2) the matvec gives a parity set instead of an order, so the set
is reported and then ordered by the count itself, which is the same rule as the count with the
even-count candidates removed. The control is the count alone with the vocabulary's index breaking its
ties. Same sample as entries 20 to 24: every 50th position from the first, 179 positions with the true
word in the vocabulary.
Number: rank over GF(2): N 500 **493**, nullity 7, 26,941 non-zero entries, 0.00 s; N 1,000 **991**,
nullity 9, 54,498 entries, 0.01 s; N 2,000 **1,950**, nullity 50, 97,652 entries, 0.07 s. Rank over
GF(7): N 500 **493**, nullity 7, 0.06 s; N 1,000 **992**, nullity 8, 0.45 s; N 2,000 **1,959**, nullity
41, 3.64 s. The least frequent word in each submatrix appears 350, 172 and 85 times. The rank is
0.986, 0.991 and 0.975 of N over GF(2) and 0.986, 0.992 and 0.980 of N over GF(7). Prediction over
GF(7): top-1 **9 of 179**, top-10 27, top-100 45, top-1000 80, mean rank **55,787.8**, median rank
**2,007**, and 27 of the 179 positions have every residue zero, so the residue orders nothing there.
The control in the same run: top-1 **21**, top-10 42, top-100 60, top-1000 87, mean rank **55,047.2**,
median rank **1,342**. Prediction over GF(2): the parity set holds **876.3** candidates on average of
360,361, and the true word is inside it at **42 of 179** positions. Inside the set, ordered by the
count: top-1 **10 of 42**, top-10 27, top-100 35, top-1000 40, mean rank **332.0**, median rank **5**.
The count alone over those same 42 positions: top-1 **8 of 42**, top-10 21, top-100 32, top-1000 39,
mean rank **439.3**, median rank **11**. Cost: 64,504,619 count comparisons over the 179 positions in
0.1 s, the two rank curves in 4.2 s, M built in 0.4 s. GF(2) elimination is 0.07 s at N 2,000 against
GF(7)'s 3.64 s, 52 times cheaper, because it is XOR on 64 bits at a time and not multiplication.
Verdict: **the rank grows linearly with N and does not flatten, so there is no compression here.** At
N 2,000 the nullity is 50 over GF(2) and 41 over GF(7) out of 2,000, about 2 per cent; the matrix is
essentially full rank and the whole language is not described by a few independent vectors. The field
arithmetic does destroy the frequency information and the accuracy drops: GF(7) is 12 top-1 short of the
count's 21 and 665 ranks worse at the median. That is a real result and it does not cancel the rank
finding, which is about the matrix and not about the prediction. The one place the field pays is GF(2)
as a filter: it cuts the field to 876.3 candidates of 360,361, and where the true word survives it the
median rank is 5 against the count's 11 and top-1 is 10 of 42 against 8, but it keeps the true word at
only 42 of the 179 positions, because the parity set holds exactly the candidates with an odd count and
the true word's count is odd at 42 positions.

### 26. The tensor product of the word vectors, and the softmax over the quadratic form
Rule: stated before measuring. A word's vector is the sum of its characters' points, one point per
character, which is `(S, 0, -S, P, 0, -P)` with `S` the sum of the character numbers and `P` the sum of
their places. Variant 1 accumulates `T = the sum over every word read so far of v outer v` and scores
a candidate by `v_c x T x v_c`, the quadratic form. Variant 2 accumulates `T = the sum over every
consecutive pair read so far of v_t outer v_(t+1)` and scores a candidate by `v_context x T x v_c`, the
context being the word just read. Both scores are turned into a softmax with the largest score
subtracted before exponentiating, at **temperature 1**, and the candidates are ordered by the softmax
value, ties going to the smaller vocabulary index. The control is the count alone with the index
breaking its ties. Same sample as entries 20 to 25: every 50th position from the first, 179 positions
with the true word in the vocabulary.
Number: the vocabulary's 360,361 words take **12,942 distinct `(S, P)` pairs**. Each tensor is 6 by 6
with **16 non-zero entries** at the last sampled position, and both together are **1,152 bytes** at 16
bytes an entry. The collapse: variant 1's score is exactly `A*S*S + 2*B*S*P + C*P*P`, a quadratic form
in two numbers, with **0 mismatches over 64,504,619 candidate scores**; variant 2's score is exactly
`alpha*S + beta*P`, a plain dot product, with **0 mismatches**; and the 360,361 candidates take exactly
**12,942 distinct scores** at the first sampled position, one for each `(S, P)` pair. The softmax: with
the largest score subtracted and temperature 1, **1.0 of 360,361** candidates gets a non-zero
probability on average and the mean largest probability is **1.0000**, so the softmax is saturated and
its order is the vocabulary's own index order. The true word's score is shared by **183.4** candidates
on average in both variants, and the two variants give the true word the same rank at **179 of 179**
positions. Ranks: **count control** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank
**55,047.2**, median rank **1,342**. **Variant 1 by the softmax** top-1 **0**, top-10 0, top-100 22,
top-1000 53, mean rank **67,822.3**, median rank **18,313**; **variant 1 by the raw score** top-1 **0**,
top-10 0, top-100 0, top-1000 0, mean rank **298,929.2**, median rank **326,248**. **Variant 2** gives
the same six numbers as variant 1, by the softmax and by the raw score, at every figure. Cost:
64,504,619 count comparisons over the 179 positions in 7.1 s, the count built in 0.4 s, the two
tensors accumulated in 36 multiply-adds a word.
Verdict: **both variants lose to the count on every figure, and the tensor is not adding anything.**
Top-1 is 0 against 21; the median is 18,313 against 1,342 by the softmax and 326,248 against 1,342 by
the raw score. The tensor collapses exactly, and the numbers say why: a word's vector carries only two
numbers, so the 6x6 tensor reduces to a 2x2 quadratic form (`A`, `B`, `C`) and, for the pairs, to a
straight line (`alpha`, `beta`); 12,942 classes cover the whole vocabulary and the score is constant on
each class. The softmax then collapses the other way: the scores are integers of order `S*S*T`, so with
temperature 1 every candidate but the largest underflows to exactly zero, and ordering by the softmax
value is ordering by the vocabulary index. That is why the softmax rank (median 18,313) is better than
the raw score rank (median 326,248): the tensor's score is worse than the vocabulary's own order.

### 27. The tensor over the triangles of the word's polygon
Rule: stated before measuring. A word is its points, one per character, each point `(n, 0, -n, W, 0,
-W)`, in reading order, and those points are the polygon's vertices **in that order**. The polygon is
triangulated by the **fan from its first point**: the triangles are `(v0, v1, v2)`, `(v0, v2, v3)` and
so on, which is `n - 2` triangles for a word of `n` characters. Each triangle's vector is the sum of
its three vertex products: at each vertex the two edges leaving it are multiplied (the second
conjugated), so the value part of the product carries the angle's dot and the triangle's area and the
`e` part carries the same on the places. `T = the sum over every triangle of every word read so far of
t outer t`. A candidate is scored by the sum over its own triangles of `t x T x t` divided by the number
of its triangles; a word of fewer than three characters has no triangle and scores zero. The scores are
kept as fractions and compared exactly by cross multiplication. The control is the count alone with the
vocabulary's index breaking its ties. Same sample as entries 20 to 26: every 50th position from the
first, 179 positions with the true word in the vocabulary.
Number: the vocabulary holds **1,927,884 triangles**, and 856 of its 360,361 words are shorter than
three characters and carry none; the words with a triangle run from 3 to 47 characters, so a word
carries 2 numbers per character for its points and one 6-coordinate vector per triangle, **11,567,304
numbers** over the whole vocabulary. The classes: the words take **351,705 distinct (triangles, sum of
V*V, sum of V*W, sum of W*W) classes**, and at the first sampled position the 360,361 candidates take
**351,704 distinct scores**, one class per word almost exactly. The identity: a triangle's score is
exactly `A*(sum of V*V) + 2*B*(sum of V*W) + C*(sum of W*W)`, with **0 mismatches over 360,361
candidates** and 1,927,884 triangles contracted. `T` is 6 by 6 with all **36 entries non-zero** at the
last sampled position, 576 bytes. Ranks: **count control** top-1 **21 of 179**, top-10 42, top-100 60,
top-1000 87, mean rank **55,047.2**, median rank **1,342**. **Triangles** top-1 **0**, top-10 0,
top-100 0, top-1000 0, mean rank **250,015.0**, median rank **261,495**. Cost: 64,504,619 count
comparisons over the 179 positions in 1.6 s, the 360,361 candidate shapes built in 0.2 s.
Verdict: **the collapse is gone and the score is still useless.** 351,704 distinct scores for 360,361
words is as far from the 12,942 classes of entry 26 as this line has been, so the triangles do buy
independent numbers, and the exact identity above shows the score is a quadratic form in the triangle's
two numbers summed over the word's triangles, nothing less. But the ranking is worse than the index
order: top-1 0 against 21, mean rank 250,015.0 against 55,047.2 and median 261,495 against 1,342, so
the true word sits in the bottom third of the vocabulary under this score. More independent numbers did
not become more signal; the triangles make every word's score distinct and the distinct scores point
the wrong way.

### 28. Custom layers over the tensor: stacks of sum, min, max and product
Rule: stated before measuring. M is the transition matrix of entry 24. The tensor at a position is the
**four** rows of M for the four words just read, most recent first. A layer is one fold over those
rows, element by element, using only sum, min, max or product; a stack is a sequence of such folds,
the first taking the two most recent rows and each later one taking the result and the next row. The
closing `sum` of every stack is the plain contraction with the one-hot context, which leaves the row as
it is, so the plain sum stack is the count itself and is the build check. A candidate **survives** a
stack when its score is above zero. Same sample as entries 20 to 27: every 50th position from the
first, 179 positions with the true word in the vocabulary.
Number: **plain sum** (the build check) top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean
rank **55,047.2**, median rank **1,342**, **1,062.4** survivors, the true word survives at **70 of 179**
- the count control exactly. **sum then min then sum** top-1 **3**, top-10 17, top-100 38, top-1000 61,
mean **66,678.6**, median **14,807**, 82.4 survivors, the true word survives at 28. **sum then product
then sum** top-1 **6**, top-10 16, top-100 38, top-1000 61, mean **66,679.0**, median **14,807**, 82.4
survivors, 28. **sum then max then sum** top-1 **9**, top-10 27, top-100 61, top-1000 88, mean
**48,425.8**, median **1,154**, 2,890.5 survivors, 89. **min then sum** top-1 **8**, top-10 20, top-100
36, top-1000 59, mean **67,269.6**, median **16,107**, **13.4** survivors, **21**. **product then sum**
top-1 **9**, top-10 20, top-100 36, top-1000 59, mean **67,269.2**, median **16,107**, **13.4**
survivors, **21**. **The deeper stack**, `max(sum of the first two rows, sum of the last two)` (the
winning stack run twice over four rows and folded with max): top-1 **11**, top-10 26, top-100 56,
top-1000 86, mean **46,707.7**, median **1,586**, 3,985.8 survivors, **97**. Cost: 451,532,333 scores
over the 179 positions in 1.3 s, M built in 0.4 s.
Verdict: **one stack beats the median and none beats top-1.** `sum then max then sum` is the only one
that improves the median, by **188 ranks** (1,154 against 1,342), and it also improves the mean by
**6,621.4**, top-100 by 1 and top-1000 by 1, while losing top-1 by 12 and top-10 by 15. The deeper
stack has the best mean of all (46,707.7) and the most survivors (3,985.8) but its median 1,586 is
**244 worse** than the count's and its top-1 is 11. The filters are losses by the rule that matters:
`min` and `product` cut 360,361 candidates to **13.4**, but they keep the correct word at only **21 of
179** positions, so they drop the answer four times out of five; the GF(2) filter of entry 25 kept it at
42 of 179 with 876.3 survivors, so it was a better filter than either. `max` is not a filter at all: it
keeps 2,890.5 candidates and the true word at 89 of 179, which is more than the count's own 70, and
that is where its gain comes from.

### 29. The state is the matrix, and the words are grouped by their rows
Rule: stated before measuring. The state is M alone, the count of word j after word i, and the list of
words read is dropped as the state. The similarity of two rows is the **cosine** between them, the dot
product of the two rows over the square root of the product of their own dot products, so a frequent
word's length does not dominate. It is computed over the **3,000 most frequent words**, and a word's
group is the **10** rows with the largest cosine above zero. Variant A, the ordered one, scores a
candidate by its own count after the context word plus **the mean of its group's counts after the
context word**, weight 1; variant B scores a candidate by its own count plus the mean of **the context
word's group's** counts of it, which is the only one of the two that can fill a row that is empty. Both
are kept as fractions and compared exactly by cross multiplication. The control is the count alone with
the vocabulary's index breaking its ties. Same sample as entries 20 to 28: every 50th position from the
first, 179 positions with the true word in the vocabulary.
Number: M is **1,235,743 non-zero entries, 14,828,916 bytes**, and it is fixed: the vocabulary and its
counts are built before the first position and the state does not grow as the text is read. **2,992 of
the 3,000 words have at least one neighbour**; the neighbour sets hold **10.0** words on average and at
most **10**, over 23,451,330 shared-row pairs, in 0.6 s. The evidence: **27 of 179** positions have no
evidence from the count at all, and the group fills **0 of them** under variant A and **0 of them** under
variant B. Ranks: **count control** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank
**55,047.2**, median rank **1,342**. **Variant A, the candidate's group** top-1 **21**, top-10 44,
top-100 58, top-1000 86, mean rank **62,803.5**, median rank **1,902**. **Variant B, the context word's
group** top-1 **22**, top-10 42, top-100 61, top-1000 92, mean rank **51,505.8**, median rank **916**.
Cost: 64,504,619 comparisons over the 179 positions in 0.7 s, the groups in 0.6 s, M in 0.3 s; the Gram
matrix over the 3,000 words is 72,000,000 bytes.
Verdict: **the ordered variant loses and the groups fill nothing.** Variant A, the one ordered, moves the
median the wrong way by **560 ranks** (1,902 against 1,342) and its mean by 7,756.3, gaining only top-10
(44 against 42). Variant B does move the median, by **426 ranks** to 916, and gains top-1 by 1, top-100
by 1 and top-1000 by 5 while being level at top-10; it costs 72 MB of Gram matrix and 0.6 s, which is
four times the memory of M itself for 426 ranks. Neither variant fills a single one of the 27 positions
with no count evidence, and the reason is structural: both read the row of the context word, so where
that row is empty the group has nothing to read either. The 27 positions stay empty.

### 30. The matrix as a function of the points, computed on demand
Rule: stated before measuring. A cell `(i, j)` is `SCALE / (1 + d)`, where `d` is the symmetric Chamfer
distance on the lattice between the points of word `i` and the points of word `j`, `SCALE` is 1,000, so
the cell is computed from the two words' points and nothing else and no count is stored anywhere. This
relation rather than another because it is the line's own lattice distance on the point sets, the same
one entries 18 to 21 and 26 measured. The row of a word is computed on demand; the one-step score is the
row of the word before the position, and the two-step score multiplies the rows of the two words before
it, so a candidate has to be close to both. Both are kept as fractions and compared exactly by cross
multiplication. The control is the count of entries 22 and 24 on the identical sample, quoted rather
than rebuilt, because building it would store the counts and this build stores nothing beyond the
vocabulary. Same sample as entries 20 to 29: every 50th position from the first, 179 positions with the
true word in the vocabulary.
Number: the vocabulary holds **2,648,529 points**, **127,129,392 bytes** for the candidate point sets at
48 bytes a point, and nothing else is held: no matrix, no counts. **One step, the row computed on
demand**: top-1 **0 of 179**, top-10 0, top-100 3, top-1000 6, mean rank **139,128.8**, median rank
**104,040**. **Two steps**: top-1 **0**, top-10 1, top-100 4, top-1000 8, mean rank **122,877.1**,
median rank **81,989**. The count control on the same 179 positions: top-1 **21**, top-10 42, top-100
60, top-1000 87, mean rank **55,047.2**, median rank **1,342**. Cost: **129,009,238 chamfer computations
in 58.5 s, which is 0.33 s a position**.
Verdict: **it repeats the failure, and the matrix form is not a new model.** Because the cell depends on
the pair alone, the row of the context word *is* the direct score of entries 19 to 21 with a different
name: same relation, same point sets, same numbers class. One step gives top-1 0 and a median of
**104,040**, which is **102,698 ranks worse** than the count's 1,342 and 77 times it, so nothing was
gained by writing the relation as a matrix and computing it on demand. The second pass does help - mean
139,128.8 to **122,877.1**, median 104,040 to **81,989**, top-100 3 to 4, top-1000 6 to 8 - so the
longer context is worth **22,051 ranks at the median**, and it is still **80 times worse** than the
count. Stopped there rather than tuning it, as ordered.

### 31. The two-layer form: a hidden layer of k classes between the words
Rule: stated before measuring. `G` is word to class: the k classes are the k most frequent words, and
every word is assigned to the seed whose row has the largest cosine with its own row, ties to the smaller
seed, and a word that shares no column with any seed goes to the first seed's class. `H` is class to
word: the class row is the sum of the rows of the words in the class, which is the counts and nothing
else. The prediction is `logits = H x (G x context)`, so the logits are the class row of the context
word, and a stable softmax over the logits with the largest subtracted at temperature 1 orders the
candidates. Nothing is trained: G and H are computed from the counts and the rows. The control is the
count alone with the vocabulary's index breaking its ties. Same sample as entries 20 to 30: every 50th
position from the first, 179 positions with the true word in the vocabulary.
Number: **k 64**: H holds 629,247 non-zero entries, 7,550,964 bytes; the class row carries **16,677.18**
times the mass of the word's own row, so the word's own row is **0.00006** of the class row; built in 0.2
s; top-1 **17 of 179**, top-10 24, top-100 40, top-1000 67, mean rank **64,910.7**, median rank
**13,478**. **k 256**: 722,687 entries, 8,672,244 bytes; **7,696.05** times the mass, own row **0.00013**;
0.3 s; top-1 **17**, top-10 29, top-100 48, top-1000 77, mean rank **61,192.5**, median rank **3,254**.
**k 1,024**: 799,394 entries, 9,592,728 bytes; **4,995.22** times the mass, own row **0.00020**; 0.8 s;
top-1 **19**, top-10 40, top-100 61, top-1000 87, mean rank **54,026.4**, median rank **1,427**. The
control in the same run: top-1 **21**, top-10 42, top-100 60, top-1000 87, mean rank **55,047.2**, median
rank **1,342**. Positions with no evidence at all: **27 at every k**, the same as the plain count, because
those positions' previous word is not in the vocabulary at all. Cost: the whole run 3.6 s, M built in 0.4
s.
Verdict: **no k beats the plain count, and the hidden layer does not earn its cost.** The median is
**13,478, 3,254 and 1,427** against 1,342, so the closest, k 1,024, is still **85 ranks short**, and the
small k are far worse (12,136 and 1,912 ranks short). k 1,024 does beat the mean by **1,020.8** and
top-100 by 1, is level at top-1000, and loses top-1 by 2 and top-10 by 2. The two numbers asked for: the
class row loses **no** count, because it is a sum that contains the word's own row, so what a small k
costs is dilution and not missing mass - the class row is **16,677.18, 7,696.05 and 4,995.22** times the
word's own row - and the positions with no evidence stay at **27** at every k, so the hidden layer fills
none of them either. A layer of 1,024 classes costs 9.6 MB of H and 0.8 s and returns 85 ranks at the
median worse than the plain count it was built from.

### 32. The frequency correction before the softmax
Rule: stated before measuring. The chain is `logits = D_c inverse x M x D_w inverse x context`, then a
stable softmax over the logits with the largest subtracted at temperature 1. `D_w` is the diagonal of
each candidate's own count in the corpus, so a frequent word does not win for being frequent; `D_c` is
the diagonal of the context word's row total, which is one number for the whole position. Variant 1
divides by the candidate's frequency only, variant 2 by both, variant 3 takes the log of variant 2 with a
zero count placed below every positive count and the zeros tied, broken by the vocabulary index. The
control is the count alone with the index breaking its ties. Same sample as entries 20 to 31: every 50th
position from the first, 179 positions with the true word in the vocabulary.
Number: **count control** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank
**55,047.2**, median rank **1,342**. **Divided by the candidate's frequency** top-1 **4**, top-10 10,
top-100 32, top-1000 72, mean rank **55,487.6**, median rank **3,564**. **Divided by both** the same six
numbers: top-1 **4**, top-10 10, top-100 32, top-1000 72, mean rank **55,487.6**, median rank **3,564**.
**The log of both** the same six numbers again: top-1 **4**, top-10 10, top-100 32, top-1000 72, mean
rank **55,487.6**, median rank **3,564**. The halves, control against the best variant: the true word is
in the frequent half at **174** positions, median rank **1,163** for the count and **3,368** for the
corrected one; it is in the rare half at **5** positions, median rank **339,635** for both. Cost:
64,504,619 comparisons over the 179 positions in 2.0 s, M built in 0.4 s.
Verdict: **all three variants are the same ranking and all three lose.** They are the same ranking for
two reasons, both structural: `D_c` is one number for the whole position, so dividing by it multiplies
every candidate by the same constant and cannot reorder anything, and the log is monotone, so it cannot
reorder either. What the correction actually does is divide by the candidate's frequency, and that costs
**17 top-1 hits** (4 against 21), **32 at top-10**, **28 at top-100**, **15 at top-1000**, and **2,222
ranks at the median** (3,564 against 1,342) while leaving the mean almost where it was (55,487.6 against
55,047.2). On the question the correction was supposed to answer: it does not help rare words here,
because the sample has only **5** positions where the true word is in the rare half, and their median is
**339,635** in both the plain and the corrected version; where the correction does act, on the 174
frequent-half positions, it makes the median **2,205 ranks worse** (1,163 to 3,368).

### 33. The zero-information floor
Rule: stated before measuring. The **unigram floor** orders the candidates by how often they appear in the
corpus, so the rank of the true word is its frequency rank and the pick is the most frequent word, which
appears 28,554 times. The **dictionary floor** orders them by their place in the vocabulary, which is the
order of first appearance, so the rank of the true word is its own index. The **count reference** is the
row of the transition matrix for the word before the position, the index breaking its ties. Same sample as
entries 20 to 32: every 50th position from the first, 179 positions with the true word in the vocabulary.
Number: **unigram floor** top-1 **4 of 179**, top-10 14, top-100 50, top-1000 **96**, mean rank
**19,155.6**, median rank **848**. **Dictionary floor** top-1 **0**, top-10 1, top-100 22, top-1000 53,
mean rank **67,821.3**, median rank **18,312**. **Count reference** top-1 **21**, top-10 42, top-100 60,
top-1000 87, mean rank **55,047.2**, median rank **1,342**. The gap, position by position: the count
beats the unigram floor at **79** of the 179 positions, **loses to it at 98** and ties at 2; the mean of
(floor rank minus count rank) is **-35,891.5** and its median is **-154**; **21** positions are more than
1,000 ranks better than the floor and **80** are within 1,000 either way. Cost: 64,504,619 comparisons
over the 179 positions in 0.4 s, M built in 0.4 s.
Verdict: **the count's advantage over the floor is the head and not the tail, and in positions it is
small.** In positions: the count is right 21 times against the floor's 4, which is **17 positions**; it is
in the top-10 at 42 against 14, **28 positions**; in the top-100 at 60 against 50, **10 positions**; and at
top-1000 it is behind, 87 against 96, **9 positions lost**. So the whole advantage lives in the first
hundred places and is worth 17 to 28 positions out of 179, and past that the frequency alone is better:
the floor's median is 848 against the count's 1,342, a gap of **494 ranks the wrong way**, and its mean is
19,155.6 against 55,047.2. The count beats the floor at 79 positions and loses at 98, so the median gap is
not the whole story either: 21 positions carry most of the gain, and the other 158 are a wash or a loss.
The dictionary floor is the weakest of the three and can be dropped as a reference: top-1 0, median
18,312.

### 34. The column direction: what comes before a word
Rule: stated before measuring. The row of the matrix is what follows a word, the column is what precedes
it, and a cell is both at once: `M[i][j]` is row `i` entry `j` and column `j` entry `i`, so an
**unnormalised** column score with one word of context is the count itself, number for number. The
column score measured here is the share of the candidate's own occurrences that the context accounts for,
`M[context][candidate]` over the column total, which is how often the candidate appears with any
predecessor at all. With two words of context the score is the **product of the two shares**, so the
column has to match both. The combination is the **row share times the column share**:
`M[context][candidate]` over the row total, times `M[context][candidate]` over the column total. Every
score is kept as a fraction and compared exactly by cross multiplication. References: the count
21/1,342 and the unigram floor 4/848. Same sample as entries 20 to 33.
Number: **count reference** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean rank
**55,047.2**, median rank **1,342**, 27 positions with no evidence. **Column share, one word** top-1 **4**,
top-10 10, top-100 32, top-1000 72, mean rank **55,487.6**, median rank **3,564**, 27 with no evidence.
**Column share, two words** top-1 **6**, top-10 14, top-100 35, top-1000 59, mean rank **67,272.9**,
median rank **16,107**, **75** with no evidence. **Row share times column share** top-1 **14**, top-10 24,
top-100 46, top-1000 81, mean rank **55,271.4**, median rank **2,590**, 27 with no evidence. Cost:
258,018,476 score comparisons over the 179 positions in 0.6 s, M built in 0.4 s.
Verdict: **the column does not beat the row, and the two-word column confuses more than it narrows.** The
one-word column is 17 top-1 hits short of the count (4 against 21) and **2,222 ranks worse at the median**
(3,564 against 1,342), and it is the same measurement as entry 32's frequency correction, because a word's
column total *is* its frequency: the same 4, 10, 32, 72, 55,487.6 and 3,564 come out of both. Against the
floor it loses too: the floor's median is 848. The two-word column is worse still - median **16,107**,
mean 67,272.9 - and it loses the evidence at **48 more positions** (75 against 27), so the second word
narrows the field by throwing the answer away four times in five: that is a confusion, not a narrowing.
The combination is the best of the three (14 top-1, median 2,590) and is still behind the row and behind
the floor. None of the three fills any of the 27 positions with no evidence, and the reason is the same as
in entry 29: the column share needs the context word inside the candidate's column, and at those 27
positions the context word is not in the vocabulary at all, so there is no column entry to share.

### 35. The slope: whether a word is becoming more frequent, not how often it is
Rule: stated before measuring. The **slope** of a word is its count in the last part of the corpus over
its count over the whole corpus, on two windows reported separately: the last **10 per cent** of the
corpus's words and the last **1 per cent**. A word with a **zero count in the window has a slope of
zero**, and the zero-slope words are ordered by their place in the vocabulary, which is the order of
first appearance; the denominator is the word's frequency floored at 1 so that a word with no
occurrences cannot divide by zero, and that floor never fires because every word in the vocabulary
occurs at least once. The **combined score** is the count after the context word multiplied by the
slope, kept as a fraction (`count * window count / frequency`) and compared exactly by cross
multiplication. The **slope alone** is a ranking by the slope with no counts in it at all. References:
the count 21/1,342 and the unigram floor 4/848. Same sample as entries 20 to 34: every 50th position
from the first, 179 positions with the true word in the vocabulary.
Number: the corpus is 2,102,362 words; the last 10 per cent window holds **210,236** words and **55,988**
of the 360,361 vocabulary appears in it; the last 1 per cent window holds **21,023** words and **8,796**
of the vocabulary appears in it. **Count reference** top-1 **21 of 179**, top-10 42, top-100 60,
top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**, top-10 14, top-100 50,
top-1000 **96**, mean **19,155.6**, median **848**. **Slope alone, last 10 per cent** top-1 **0**,
top-10 0, top-100 0, top-1000 **0**, mean **60,260.6**, median **49,217**. **Slope alone, last 1 per
cent** top-1 **0**, top-10 0, top-100 0, top-1000 **0**, mean **54,614.0**, median **8,145**. **Count
times slope, last 10 per cent** top-1 **19**, top-10 **49**, top-100 **63**, top-1000 87, mean
**55,406.1**, median **1,342**. **Count times slope, last 1 per cent** top-1 **18**, top-10 42, top-100
57, top-1000 80, mean **63,911.0**, median **4,424**. Cost: 387,027,714 score comparisons over the 179
positions in 0.6 s, M built in 0.4 s.
Verdict: **the slope alone is not a ranking at all, and multiplied into the count it moves the head by 7
positions and leaves the tail where it was.** The slope alone puts the true word first **0 times of 179**
in both windows and does not reach the first thousand at any position: with 8,796 words in the 1 per cent
window its median rank is **8,145**, most of the window's own vocabulary, so the ranking is the window's
word list rather than a prediction, and the 10 per cent window is worse at **49,217**, **47,875 ranks**
behind the count's 1,342. Multiplied into the count, the 10 per cent slope is the only variant that beats
anything: top-10 **49 against 42**, **7 positions** better, and top-100 **63 against 60**, 3 better; but
top-1 is **19 against 21**, 2 short, the mean is **55,406.1 against 55,047.2**, **358.9 ranks** worse,
and the median is the same **1,342**. The 1 per cent slope is worse everywhere that counts: top-1 18,
top-10 42, top-100 57, top-1000 80, mean 63,911.0, median 4,424. Against the floor the 10 per cent
combination wins the head at every measure (19 against 4, 49 against 14, 63 against 50) and loses the
tail: top-1000 **87 against 96**, 9 positions; mean **55,406.1 against 19,155.6**, **36,250.5 ranks**;
median **1,342 against 848**, **494 ranks**. So the answer to both questions is no on the tail and a
narrow yes on the head: the slope beat the count at top-10 and top-100 by 7 and 3 positions, it beat the
floor only inside the first hundred places, and **the tail is still the floor's**, unchanged at 848
against 1,342, exactly as entry 33 found it. The slope is not a direction that carries the tail; it is a
small reweighting of the head.

### 36. The softmax: each term normalised on its own, then combined with weights
Rule: stated before measuring. Three terms, all measured before: **term 1** the count of the candidate
after the context word; **term 2** that count times the slope of the candidate at the last ten per cent
window (entry 35), kept as the count times the window count over the frequency in 20-bit fixed point;
**term 3** the group score of entry 29, the count plus the mean of the counts of the context word's ten
nearest rows over the three thousand most frequent words, kept here as the group's size times the count
plus the group's rows summed, which is the same order. A softmax on one term is monotone and cannot
change that term's ranking, so **each term is normalised on its own** into a distribution over the same
360,361 words and the three are then **added with weights**. The temperature of a term is stated as a
fraction of that term's own spread at the position, the largest score less the smallest, cut into `2^shift`
steps for **shift 0, 2, 4, 6 and 8**, the exponential held at 64 parts per step; the literal **temperature
1** is the score's own units, one step per unit. The weights are **equal** because after the softmax each
term is a distribution over the same words that sums to one, so equal weight is the only choice that is
not a preference; the sweep **up-weights one term at a time by 2**, giving `1.1.1`, `2.1.1`, `1.2.1`,
`1.1.2`. The sweep is 5 temperatures times 4 weights, **20 settings**. The sample is split: the **odd
positions of the sample are the selection half, 90 of them**, and the **even positions are the report
half, 89**; the setting is picked on the odd half by the most top-10 hits, ties by the lower mean rank,
then the smaller shift, then the order of the weights. References: the count 21/1,342 and the unigram
floor 4/848. Same sample as entries 20 to 35: every 50th position from the first, 179 positions with the
true word in the vocabulary.
Number: the groups are the same ones as entry 29 - **2,992 of the 3,000 words have at least one
neighbour**, 10.0 on average and at most 10, over 23,451,330 shared-row accumulations, 72,000,000 bytes,
in 0.4 s. **27** of the 179 positions have an empty row for the context word. **Count reference** top-1
**21 of 179**, top-10 42, top-100 60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor**
top-1 **4**, top-10 14, top-100 50, top-1000 **96**, mean **19,155.6**, median **848**. **Slope alone**
(count times slope, entry 35) top-1 **19**, top-10 49, top-100 63, top-1000 87, mean 55,406.1, median
1,342. **Group alone** top-1 **22**, top-10 42, top-100 61, top-1000 92, mean 51,505.8, median **916**.
**Softmax, equal weights, temperature 1** top-1 **18**, top-10 **33**, top-100 **49**, top-1000 **70**,
mean **81,666.9**, median **14,717**. The sweep, on the 90 odd positions (top-1 / top-10 / top-100 /
top-1000 / mean / median):

| shift | weights | top-1 | top-10 | top-100 | top-1000 | mean | median |
| 0 | 1.1.1 | 8 | 22 | 32 | 40 | 61,318.4 | 2,118 |
| 0 | 2.1.1 | 8 | 21 | 32 | 40 | 61,318.6 | 2,116 |
| 0 | 1.2.1 | 8 | **23** | 32 | 40 | **61,318.1** | 2,090 |
| 0 | 1.1.2 | 8 | 22 | 32 | 40 | 61,318.6 | 2,120 |
| 2 | 1.1.1 | 8 | 20 | 32 | 39 | 65,219.1 | 2,971 |
| 2 | 2.1.1 | 8 | 20 | 32 | 39 | 65,219.4 | 2,971 |
| 2 | 1.2.1 | 8 | 21 | 32 | 39 | 65,221.6 | 3,096 |
| 2 | 1.1.2 | 8 | 20 | 32 | 39 | 65,208.7 | 2,571 |
| 4 | 1.1.1 | 8 | 21 | 32 | 40 | 66,076.7 | 1,960 |
| 4 | 2.1.1 | 8 | 21 | 32 | 40 | 66,078.3 | 2,074 |
| 4 | 1.2.1 | 8 | 22 | 32 | 40 | 66,079.1 | 2,188 |
| 4 | 1.1.2 | 8 | 21 | 32 | 40 | 66,073.0 | 1,620 |
| 6 | 1.1.1 | 4 | 14 | 29 | 35 | 76,110.8 | 16,107 |
| 6 | 2.1.1 | 4 | 14 | 29 | 35 | 76,110.8 | 16,107 |
| 6 | 1.2.1 | 4 | 15 | 29 | 35 | 76,110.7 | 16,107 |
| 6 | 1.1.2 | 4 | 13 | 29 | 35 | 76,111.1 | 16,107 |
| 8 | 1.1.1 | 7 | 13 | 21 | 28 | 96,427.9 | 29,866 |
| 8 | 2.1.1 | 9 | 13 | 21 | 28 | 96,427.8 | 29,866 |
| 8 | 1.2.1 | 6 | 13 | 21 | 28 | 96,427.9 | 29,866 |
| 8 | 1.1.2 | 8 | 13 | 21 | 28 | 96,427.8 | 29,866 |

The pick on the odd half is **shift 0, weights 1.2.1**, 23 top-10 hits and mean 61,318.1. On the **89 even
positions**, which the pick never saw: **count reference** top-1 **13**, top-10 23, top-100 30, top-1000
49, mean **43,411.2**, median **806**; **unigram floor** top-1 **1**, top-10 9, top-100 30, top-1000
**57**, mean **11,619.6**, median **333**; **softmax, shift 0, weights 1.2.1** top-1 **13**, top-10
**25**, top-100 **31**, top-1000 **52**, mean **41,442.6**, median **543**. Cost: 1,003,245,024 score
comparisons over the 179 positions in 6.6 s, M in 0.4 s, the groups in 0.4 s.
Verdict: **the softmax beat one of the two references and lost to the other, and the one it beat is the
count.** On the held-out half it is level with the count at top-1 (13 against 13), **2 positions ahead at
top-10** (25 against 23), 1 ahead at top-100, **3 ahead at top-1000** (52 against 49), **1,968.6 ranks
ahead at the mean** and **263 ranks ahead at the median** (543 against 806). It loses to the unigram
floor on the same half at every tail measure: top-1000 **52 against 57**, mean **41,442.6 against
11,619.6**, median **543 against 333**; it wins the head, 13 against 1, 25 against 9 and 31 against 30.
So the tail is still the floor's, for the fourth entry running. Two things the numbers say about the
softmax itself. **Temperature 1 is the worst setting**: 18/33/49/70 and median 14,717, worse than the
count on every measure, because with the temperature at one unit and the count's gaps in the thousands
the exponential saturates at its own maximum, each term becomes a step function on one candidate, and
the weighted sum is a vote among three argmaxes rather than a ranking. **The flattest temperature wins**:
shift 0 gives median 2,090 to 2,120 on the odd half, and the ladder gets worse monotonically to 29,866
at shift 8, so the gain is not the exponential - at shift 0 every score within a spread of the maximum
keeps between `e^-1` and 1 of the mass, so the exponential does almost nothing - it is the normalisation,
which puts the count, the slope and the group on one scale so that the group's 916 can be added to the
count's 1,342 without the count's raw size drowning it. The weights barely matter: at shift 0 all four
give top-1 8 and top-100 32, and only the top-10 moves, between 21 and 23, which is 2 positions of 90.

### 37. The confidence of a transition, instead of its count
Rule: stated before measuring. The **proportion** of a transition is `count(i, j)` over the **row total**
of the context word, which is how many followers that word was seen with, its frequency less the times
it is the last word of the corpus. The **confidence** is that proportion less a margin of `z` standard
errors of the proportion: `p - z * sqrt(p * (1 - p) / n)`, the lower end of a two-sided interval for `p`.
**z is 1.96 at the 95 per cent level**, because 95 per cent is the conventional level and because the
lower end is the statistic a pick should use: it answers how sure we are that the transition happens at
least that often. The score is held as an integer so two transitions compare exactly:
`100 * 10^6 * count - z * isqrt(10^12 * count * (n - count) / n)`, `z` in hundredths and the square root
by Newton, so **z = 0 would be the count itself**; the sweep's z of 1.00 is the check on that and the
count row is its control. `z` is swept over **1.00, 1.64, 1.96 and 2.58** on the **odd positions, the
selection half, 90 of them**, and the result is reported on the **even positions, the report half, 89**;
the pick is the most top-10 hits, ties by the lower mean rank, then the smaller z. A word that never
followed the context word has confidence zero and **can outrank a transition seen once**, which is what
the margin is for. Ties are broken by the higher count, then the vocabulary's index. References: the
count 21/1,342 and the unigram floor 4/848. Same sample as entries 20 to 36.
Number: M is **1,235,743 non-zero entries, 14,828,916 bytes**, built in 0.6 s; 179 positions scored, 22
where the true word is not in the vocabulary. **Count reference** top-1 **21 of 179**, top-10 42, top-100
60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**, top-10 14, top-100
50, top-1000 **96**, mean **19,155.6**, median **848**. **Confidence, z 1.00** top-1 **21**, top-10 42,
top-100 60, top-1000 87, mean **55,047.2**, median **1,342** - the count, number for number, as the check
predicts. **z 1.64** top-1 **19**, top-10 38, top-100 54, top-1000 78, mean **82,724.4**, median
**6,811**. **z 1.96** top-1 **18**, top-10 36, top-100 51, top-1000 71, mean **98,700.0**, median
**14,802**. **z 2.58** top-1 **17**, top-10 33, top-100 45, top-1000 64, mean **112,852.6**, median
**23,858**. On the 90 odd positions: count **8 / 19 / 30 / 38**, mean 66,553.8, median 4,898; floor
3 / 5 / 20 / 39, 26,607.9, 1,672; **z 1.00** 8 / 19 / 30 / 38, 66,553.8, 4,898; **z 1.64** 8 / 19 / 29 /
36, 82,001.7, 14,624; **z 1.96** 7 / 18 / 27 / 32, 101,783.7, 23,858; **z 2.58** 7 / 16 / 23 / 28,
117,865.3, 33,944. The pick on the odd half is **z 1.00**, 19 top-10 hits and mean 66,553.8. On the 89
even positions, which the pick never saw: **count** top-1 **13**, top-10 23, top-100 30, top-1000 49,
mean **43,411.2**, median **806**; **floor** top-1 **1**, top-10 9, top-100 30, top-1000 **57**, mean
**11,619.6**, median **333**; **the picked confidence** top-1 **13**, top-10 23, top-100 30, top-1000 49,
mean **43,411.2**, median **806**. Cost: 387,027,714 score comparisons over the 179 positions in 0.5 s.
Verdict: **it beat neither, and the reason is in the sweep: the only setting that does not lose is the
one with no margin at all, which is the count.** Every margin above zero loses to the count on every
measure and loses the tail to the floor as well: at z 1.96 the median is **14,802 against the count's
1,342 and the floor's 848**, and the mean is **98,700.0 against 55,047.2 and 19,155.6**; the margin
costs **3 top-1 hits** (18 against 21), **6 at top-10** (36 against 42) and **16 at top-1000** (71
against 87). The selection half agrees, so this is not a split artefact: on the odd positions every
positive margin is behind the count at the median (14,624, 23,858, 33,944 against 4,898), and the pick
falls on z 1.00, which reproduces the count exactly - 13 / 23 / 30 / 49, 43,411.2 and 806 on the report
half, number for number. The mechanism is plain in the arithmetic: the margin `z * sqrt(p(1-p)/n)` is
large exactly where `n` is small, so it reorders the words of a rare row almost arbitrarily, and where
`n` is large the row is already dominated by one count that no margin can overturn; between the two the
score either changes nothing or shuffles the tail. And the confidence is not a better tail either: a
word that never followed the context word scores zero, so the whole zero-count mass of the vocabulary
sits above every transition seen once, which is why the median collapses from 1,342 to 14,802 and then to
23,858.
The text: the binary gained a `generate` command, the same five seeds as the hard argmax run (frequency
rank 1, 5, 500, 5000 and 50000), twenty words at most, the count's pick and the confidence's pick side by
side, printed with no cleanup. At **z 1.96** the three common seeds write **exactly the same twenty words
as the count** and the two rare seeds, `وَلَكِنِّي` (34 occurrences) and `النّميرىّ` (4), stop at **1
word**, because no successor in their rows has a confidence above zero: the row has no confident pick at
all. At **z 1.00** all five write the same twenty words as the count. So on this corpus the confidence
does not change the text where it speaks; it only refuses to speak where the evidence is thin, which is
the same statement as the numbers above. The five outputs are in the message and not in this log.

### 38. Rank fusion: the count's rank and the frequency rank, and the smaller of the two
Rule: stated before measuring. The **count rank** of a candidate is the size of the row's tail at or
above its count: one more than the number of candidates with a higher count, plus the ones with the same
count and a lower place in the vocabulary. The **frequency rank** is its place in the corpus by
frequency, the same tie-break. The **fused order** is by the **smaller of the two ranks**, with no
constant, no weight and nothing chosen, since both ranks come from the data alone. The fused rank of a
candidate is one more than the number of candidates whose smaller rank is below it, the vocabulary's
index breaking a tie. Both ranks are integers and are compared as they are: no division, no ratio and no
square root inside the loop. References: the count 21/1,342 and the unigram floor 4/848. Same sample as
entries 20 to 37: every 50th position from the first, 179 positions with the true word in the vocabulary,
27 of them with an empty row for the context word.
Number: **count reference** top-1 **21 of 179**, top-10 42, top-100 60, top-1000 87, mean **55,047.2**,
median **1,342**. **Unigram floor** top-1 **4**, top-10 14, top-100 50, top-1000 **96**, mean
**19,155.6**, median **848**. **Fusion, the smaller rank** top-1 **3**, top-10 **42**, top-100 **68**,
top-1000 **100**, mean **20,751.6**, median **416**. Which side wins the min: for the true word the
count's rank is the smaller at **79** positions and the frequency rank at **98**, equal at **2**; at the
top of the fused order the pick comes from the count at **32** positions, from the frequency at **130**
and from a tie at **17**. Cost: 64,504,619 comparisons over the 179 positions, **360,361 comparisons and
1,801,805 operations per position** - five passes over the vocabulary - in 0.3 s, with no division and no
ratio in the loop.
Verdict: **the fusion beats both references in the tail and loses both in the head.** It is better than
either at top-100 (**68 against 60 and 50**), at top-1000 (**100 against 87 and 96**) and at the median
(**416 against 1,342 and 848**, which is **926 ranks better than the count and 432 better than the
floor**); it is level with the count at top-10 (42) and behind both at top-1 (**3 against 21 and 4**).
The mean is 20,751.6, which is **1,596.0 worse than the floor's** 19,155.6 and 34,295.6 better than the
count's 55,047.2. So the two ranks are not the same information and the min keeps the better half of
each: the frequency rank does most of the work in the body of the order - it is the smaller rank at 98 of
the 179 positions and it supplies the top pick at 130 of them - and the count is the smaller at 79. The
price is the head: taking the min hands the first place to a very frequent word whenever a rare word's
frequency rank is small, so the count's 21 top-1 hits fall to 3 while the tail improves. That is the
opposite trade from entry 33, where the floor won the tail and the count won the head by 17, 28 and 10
positions; here the tail gain is 926 ranks at the median and the head loss is 18 top-1 hits.

### 39. The scaling curve: what the count learns as the text grows
Rule: stated before measuring. The count is trained on **prefixes of the corpus at 1, 5, 10, 25, 50 and
100 per cent of its words** and measured on **the same 179 positions at every size** - the positions of
entries 20 to 38 whose true word is in the full corpus vocabulary - against the unigram floor at the same
size. The rank is measured inside the prefix's own vocabulary, so the candidate set grows with the data
and every row carries its own chance. A word the prefix does not have is counted at **rank vocabulary
plus one**, below every word it has, so the same 179 positions are scored at every size. The **eval is
never part of a prefix**: it is a separate file, its first 32 bytes do not occur in the corpus, and the
ten-word windows the two share are counted - **16 of the eval's 10,089 windows** - so the separation is a
number and not a claim; the training text is the corpus alone at every size. The curve is fitted with
**`y = a * N^b`**, `N` the words of the prefix, fitted in the original units: `b` by a grid from -1 to 1
in steps of 0.01, `a` by least squares for each `b`, and the `b` with the smallest sum of squared
residuals kept; `r2` and the residual of every point are printed with the constants. The median is fitted
as a **fraction of the vocabulary**, because the vocabulary itself grows 65 times over these six sizes
and an absolute rank is not comparable across them; chance on that scale is 0.5. Every score is an
integer and no division or ratio is inside the loop; the floor's rank is a table built once and costs
nothing per position.
Number: 201 positions were sampled and 22 have a true word outside the full vocabulary, so **179** are
scored at every size. At each size: words, distinct, non-zero entries, positions with no evidence for the
count, positions where the prefix lacks the true word, then the count's and the floor's top-1 / top-10 /
top-100 / top-1000 / mean / median, the median as a fraction of the vocabulary, comparisons per position
and the time.

| size | words | distinct | entries | no evidence | not in prefix | count top-1 / 10 / 100 / 1000 | count mean | count median | fraction | floor top-1 / 10 / 100 / 1000 | floor mean | floor median | fraction | per position | s |
| 1% | 21,023 | 5,557 | 15,087 | 123 | 114 | 0 / 4 / 20 / 54 | 3,787.5 | 5,558 | 1.00018 | 0 / 15 / 36 / 57 | 3,723.5 | 5,558 | 1.00018 | 2,018 | 0.00 |
| 5% | 105,118 | 23,334 | 66,548 | 92 | 85 | 3 / 9 / 27 / 58 | 13,288.2 | 18,312 | 0.78478 | 4 / 15 / 40 / 71 | 12,003.0 | 11,108 | 0.47604 | 12,254 | 0.00 |
| 10% | 210,236 | 40,884 | 117,565 | 73 | 61 | 3 / 14 / 35 / 64 | 19,430.5 | 14,806 | 0.36215 | 0 / 11 / 41 / 68 | 17,512.7 | 5,082 | 0.12430 | 26,951 | 0.00 |
| 25% | 525,590 | 84,449 | 258,640 | 64 | 50 | 5 / 17 / 38 / 64 | 31,939.8 | 14,806 | 0.17532 | 0 / 7 / 33 / 65 | 28,828.3 | 5,807 | 0.06876 | 60,860 | 0.00 |
| 50% | 1,051,181 | 168,361 | 531,080 | 54 | 32 | 6 / 18 / 40 / 66 | 50,006.9 | 14,701 | 0.08732 | 0 / 7 / 30 / 70 | 41,334.4 | 2,909 | 0.01728 | 138,263 | 0.01 |
| 100% | 2,102,362 | 360,361 | 1,235,743 | 27 | 0 | 21 / 42 / 60 / 87 | 55,047.2 | 1,342 | 0.00372 | 4 / 14 / 50 / 96 | 19,155.6 | 848 | 0.00235 | 360,361 | 0.03 |

Fits: **top-1 count** `a 0.000009`, `b 1.000000`, `r2 0.922836`, residuals `-0.19, 2.03, 1.06, 0.15,
-3.70, 1.61`. **Median fraction count** `a 94.438834`, `b -0.450000`, `r2 0.867097`, residuals `-0.07,
0.27, -0.02, -0.08, -0.10, -0.13`. **top-1 floor** `a 0.000002`, `b 1.000000`, `r2 0.124010`,
residuals `-0.03, 3.84, -0.32, -0.79, -1.58, 0.83`. **Median fraction floor** `a 979.668712`,
`b -0.690000`, `r2 0.957175`, residuals `-0.02, 0.14, -0.08, -0.04, -0.05, -0.04`. The gap, size by
size: the count's top-1 less the floor's is **0, -1, 3, 5, 6, 17**, and the floor's median fraction less
the count's is **0.00000, -0.30873, -0.23784, -0.10656, -0.07004, -0.00137**. Cost: 107,526,520
comparisons over 1,074 position-measurements in 1.5 s.
Verdict: **the curve is not flat: the method does scale with data, and the head scales linearly while the
tail scales as a power law that is slower than the unigram floor's.** top-1 grows as `0.000009 * N^1.000`
with `r2` 0.92 and every one of the six points inside 3.7 hits of the fit: one top-1 hit per **111,000
words**, so the 21 hits at 2,102,362 words become **100 hits at about 11 million words**. The median
fraction falls as `94.44 * N^-0.450` with `r2` 0.87, from 1.00018 of the vocabulary at 1 per cent to
0.00372 at 100 - a factor of **269** - while the floor's falls as `979.67 * N^-0.690`, a factor of
**426**, which is why the floor's advantage in the median narrows from 0.30873 of the vocabulary to
0.00137 without ever going the count's way. The mechanism that was supposed to shrink does: the positions
with no evidence for the count go **123, 92, 73, 64, 54, 27**, and the positions whose true word the
prefix does not even contain go **114, 85, 61, 50, 32, 0**. The count's advantage over the floor appears
only from 10 per cent on (3, 5, 6, 17 top-1 positions) and it grows with the data, so the head advantage
is real and increasing; what does not happen is the count overtaking the floor in the tail. Two caveats
that belong with these numbers. The fixed thresholds top-10, top-100 and top-1000 get **harder** as the
vocabulary grows 65 times over the six sizes, so a flat count at a fixed threshold is an improvement
relative to chance and not a plateau; and the cost per position is exactly the vocabulary, one comparison
per candidate - **2,018 to 360,361 comparisons per position**, 0.00 to 0.03 s per size - so the accuracy
is bought linearly in time as well as in data.

### 40. The two regimes: the count where the word is in the row, the frequency where it is not
Rule: stated before measuring. The switch is **structural and not fitted**: a candidate that appears in
the context word's row at all - **count greater than zero**, a fact about the data - is ranked by its
**count rank**, the size of the row's tail at or above its count, and a candidate that does not appear in
the row is ranked by its **frequency rank**, its place in the corpus by frequency. No minimum, no weight,
no threshold and no constant. Two readings of that one switch are measured and both are printed:
**(a)** the switch gives every candidate one rank and the order is by that rank; **(b)** the same switch
with the words outside the row placed strictly below every word inside it, so presence in the row decides
the block and the block's own rank orders within it. Every score is an integer and two scores are
compared as they are: no division and no ratio inside the loop. The fusion of entry 38 is recomputed
beside them for comparison. Same sample as entries 20 to 39: every 50th position from the first, 179
positions with the true word in the vocabulary.
Number: the true word appears in the context word's row at **70** positions and does not at **109**;
**27** of the 179 have an empty row for the context word. In the row the count's rank is better than the
floor's at **64** positions, worse at **4** and equal at **2**; out of the row it is better at **15**,
worse at **94** and equal at **0**. **Count reference** top-1 **21 of 179**, top-10 42, top-100 60,
top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**, top-10 14, top-100 50,
top-1000 **96**, mean **19,155.6**, median **848**. **Fusion** top-1 **3**, top-10 42, top-100 68,
top-1000 **100**, mean **20,751.6**, median **416**. **Switch, one rank (a)** top-1 **14**, top-10
**45**, top-100 **69**, top-1000 **104**, mean **16,122.6**, median **333**. **Switch, out of row below
(b)** top-1 **22**, top-10 **45**, top-100 **69**, top-1000 **105**, mean **16,055.2**, median **299**.
Cost: 193,513,857 comparisons over the 179 positions, **1,081,083 comparisons and 2,162,166 operations per
position** - six passes over the vocabulary - in 0.4 s, with no division and no ratio in the loop.
Verdict: **the prediction holds, and both readings of the switch are the best formulation on the line.**
The switch keeps the count's head and takes the floor's tail. Reading (a) beats the fusion on top-1 by
**11 positions** (14 against 3) and the count on the median by **1,009 ranks** (333 against 1,342), and
it beats all three references on top-10 (45 against 42, 14 and 42), top-100 (69 against 60, 50 and 68),
top-1000 (104 against 87, 96 and 100), the mean (16,122.6 against 55,047.2, 19,155.6 and 20,751.6) and
the median (333 against 1,342, 848 and 416); its one loss is top-1 against the count, **7 positions** (14
against 21). Reading (b), with the block boundary made explicit, is better on every measure: top-1 **22
against the count's 21**, top-10 45, top-100 69, top-1000 105, mean **16,055.2** and median **299**, so
it beats the count at the count's own measure by 1 position, the floor's median by **549 ranks** and the
fusion's by **117**. The regime split is the whole story and it agrees with the analysis lane's table:
where the word is in the row the count is the better rank at 64 of 70 positions, and where it is not the
count is the worse rank at 94 of 109, so a rule that asks only "is the count above zero" predicts the
winner at **158** of the 179 positions and needs no fitted number to do it. The 27 empty-row positions
fall entirely in the second regime, where the rule is exactly the unigram floor, which is why they no
longer cost what they cost the count.

### 41. Three levels: the previous word's row, the two previous words' row, then the frequency
Rule: stated before measuring. **Level 1**: a candidate whose count after the previous word is above zero
is ranked by that count. **Level 2**: a candidate that level 1 does not have and whose count after the
previous two words taken together is above zero is ranked by that count. **Level 3**: everything else is
ranked by its corpus frequency. Each level is decided by the same structural question - is the candidate
present at this level at all - so there is no threshold, no weight and no smoothing constant. The blocks
are ordered by level, then by the level's own rank, then by the vocabulary's index, which is the reading
of the switch that entry 40 measured and the one the line uses. The two-word level costs one more table:
every three words in a row, the key of the two-word context, the word that follows it and how often, as
one sorted table of sixteen bytes a row, its row found by binary search. The two-level switch of entry 40
is recomputed beside it. Same sample as entries 20 to 40: every 50th position from the first, 179
positions with the true word in the vocabulary.
Number: the trigram table is **1,669,327 distinct rows, 26,709,232 bytes**, built in 0.3 s; **56** of the
179 positions have a non-empty row for the two previous words together, and **27** have an empty row for
the previous word. **Level 1 decides 70 positions, level 2 decides 0 and level 3 decides 109**: of the
109 positions the bigram leaves empty, the two-word level decides **0** and leaves **109** to the
frequency. The structural check: **0** candidates over the 179 positions have a count above zero after the
two previous words and a count of zero after the previous word alone. Ranks: **count** top-1 **21**,
top-10 42, top-100 60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**,
top-10 14, top-100 50, top-1000 **96**, mean **19,155.6**, median **848**. **Two levels** top-1 **22**,
top-10 **45**, top-100 **69**, top-1000 **105**, mean **16,055.2**, median **299**. **Three levels** top-1
**22**, top-10 **45**, top-100 **69**, top-1000 **105**, mean **16,055.2**, median **299**. Cost:
64,504,619 comparisons over the 179 positions, **360,361 comparisons and 1,441,444 operations per
position** - four passes over the vocabulary - in 0.4 s, plus the 26,709,232 bytes and 0.3 s of the
trigram table.
Verdict: **the second level decides none of the 109, and the reason is structural, not sparse data: a
longer context cannot contain a word the shorter one does not.** A word that follows the pair `(a, b)`
also follows `b`, so the row of the two-word context is a subset of the row of the one-word context, and
the count after the pair is never above zero where the count after the word alone is zero - the check
finds **0** such candidates across the 179 positions. The three-level rule therefore reduces to the
two-level rule number for number: **22/45/69/105, mean 16,055.2, median 299** on both rows, and the
second row adds no decision at all. What the feature costs is real: **26,709,232 bytes**, which is **1.8
times** the bigram matrix's 14,828,916, and 0.3 s to build, for zero positions. What a longer context can
do is **re-order** the words that are already in the shorter row, which is a different question from the
one the switch asks - presence - and the answer to "add a level" on this data is no.

### 42. The magnitudes inside the count regime: the row probability times the corpus probability
Rule: stated before measuring. A rank throws magnitude away: rank 1 next to rank 2 reads the same whether
the counts behind them are a thousand against one or two against one, and that ratio is real information.
So inside the count regime the candidates are scored by the **product of their probability within the row
and their probability in the corpus** - the count over the row total, times the frequency over the corpus
words - and ordered by that product. Since the row total and the corpus size are the same for every
candidate at a position, the order of the product is the order of **count times frequency**, which is one
integer multiplication and no division. The product is **zero for a candidate that is not in the row**, so
the switch of entry 40 still owns that regime and the backoff of entry 41 still runs behind it; this is a
refinement inside one regime only, not a replacement. Ties are broken by the vocabulary's index. Same
sample as entries 20 to 41: every 50th position from the first, 179 positions with the true word in the
vocabulary.
Number: the product changes the winner at **66 of the 179 positions**, **36** of them where the true word
is in the row - the count regime of **70** - and the other 30 where the row exists but the true word is
not in it. Of those 66, the true word's rank **moved toward it at 45** and **away at 19**; the true word
**became the winner at 4** positions and **stopped being it at 6**. Ranks: **count** top-1 **21**,
top-10 42, top-100 60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**,
top-10 14, top-100 50, top-1000 **96**, mean **19,155.6**, median **848**. **Switch, two levels** top-1
**22**, top-10 **45**, top-100 **69**, top-1000 **105**, mean **16,055.2**, median **299**. **Switch,
three levels** the same numbers. **Product inside the count regime** top-1 **20**, top-10 **46**, top-100
**70**, top-1000 **106**, mean **16,017.6**, median **333**. Cost: 129,009,238 comparisons over the 179
positions, **720,722 comparisons and 2,162,166 operations per position** - six passes over the vocabulary
- in 0.5 s, plus the trigram table's 26,709,232 bytes; no division and no ratio in the loop.
Verdict: **the magnitudes are real information and they buy the body, not the head.** The product beats
the switch at top-10 (**46 against 45**), top-100 (**70 against 69**), top-1000 (**106 against 105**) and
the mean (**16,017.6 against 16,055.2**, 37.6 ranks better), and on those four it beats the count and the
floor as well; it loses at top-1 by **2 positions** (20 against 22) and at the median by **34 ranks**
(333 against 299). The flips say why: 45 of the 66 changed positions move the true word up, so the ratio
is doing the work the user pointed at, but at the head the trade is a wash - the true word became the
winner at 4 positions and stopped being it at 6, which is exactly 22 - 6 + 4 = 20. So the switch stays
the rule and the product is recorded as a measured refinement: four of the six measures improve and the
two headline measures, top-1 and the median, do not.

### 43. The loop of base three: acc = ((acc mod 3) times the frequency) divided by 3, K times
Rule: stated before measuring. For every candidate the loop starts from its **count in the row**,
`acc = count`, and runs **K iterations** of `acc = ((acc mod 3) * f) / 3`, with `f` the candidate's corpus
frequency and the division the **integer quotient** - a division by three is not a bit shift, and the
quotient is what the shift stands for. The candidates are ordered by the final `acc`, the vocabulary's
index breaking a tie. Two more forms are measured with it: the same three operations **mirrored**,
`acc = ((acc / 3) * f) mod 3`, and the **frequency left out**, `acc = (acc mod 3) / 3`, which is the
count's base-three digits alone. The collapse check comes first, because it decides everything. K is
stated: **1 and 3** are both run, so the effect of the number of iterations is a number and not an
assumption. The loop runs in the one measurement function of entries 40 to 42, rebuilt on `main` `f75457a`
after entries 41 and 42 merged, so the reference rows here are that tree's own rows: the three-level switch,
which is the two-level switch number for number because level 2 decides nothing (entry 41), and the product
inside the count regime (entry 42). Same sample as entries 20 to 42.
Number: the collapse check - the final `acc` takes at most **336 distinct values** at any position,
against **15.7 distinct counts** at a position on average, and 27 positions have an empty row; the winner
changes against the plain count at **147** positions for K 1, **152** for K 3, **162** for the mirrored
order and **179** for the loop without the frequency. Ranks: **count** top-1 **21**, top-10 42, top-100
60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**, top-10 14, top-100
50, top-1000 **96**, mean **19,155.6**, median **848**. **Switch** top-1 **22**, top-10 **45**, top-100
**69**, top-1000 **105**, mean **16,055.2**, median **299**. **K 1** top-1 **9**, top-10 **23**, top-100
**43**, top-1000 **72**, mean **63,146.7**, median **6,674**. **K 3** top-1 **9**, top-10 **17**, top-100
**23**, top-1000 **58**, mean **65,686.4**, median **14,810**. **Mirrored order** top-1 **4**, top-10 18,
top-100 36, top-1000 66, mean 63,453.6, median 14,806. **Without the frequency** top-1 **0**, top-10 **1**,
top-100 **22**, top-1000 **53**, mean **67,821.3**, median **18,312** - which is the dictionary floor of
entry 33, number for number, because with the frequency gone the loop is a constant and the order is the
vocabulary's index. Cost: 645,046,190 comparisons over the 179 positions, **3,603,610 comparisons and
5,045,054 operations per position** - fourteen passes over the vocabulary, ten of them the four forms of
the loop - in 1.6 s, with no division by anything but three and no ratio anywhere in the loop.
Verdict: **the loop is not another way of writing the count, and it is a much worse order.** The collapse
does not happen in the direction that would have made it harmless: it is not that the order comes out the
same, it is that **147 of the 179 winners change** and the new order is unrelated to the magnitude - a
count of a thousand with a rare frequency can land below a count of two with a common one, which is what
`mod 3` does to a number before multiplying it back. The ranks follow: **9 top-1 hits against the count's
21 and the switch's 22**, a median of **6,674 against 1,342 and 299**, and a mean of 63,146.7 against
55,047.2 and 16,055.2. **The number of iterations does something and it does the wrong thing**: K 3 keeps
top-1 at 9 and loses top-10 (17 against 23), top-100 (23 against 43), top-1000 (58 against 72) and the
median (14,810 against 6,674), so more passes mix the frequency in more times and move further from the
count. The two variants that take the multiply out of the state - the mirrored order and the loop without
the frequency - are worse still, and the last one is a constant: 0 top-1, 1 top-10, median 18,312, the
dictionary floor exactly. So the residue of the count, multiplied by the frequency, carries less than the
count did; the loop is a loss, and no K rescues it. It is a loss against the product of entry 42 as well,
which keeps the count's magnitude and lands at 20/46/70/106, mean 16,017.6, median 333: the loop gives up
the magnitude to gain a residue, and the residue is worth less than what it replaced.

### 44. The class sequence as the tie-break inside a count block
Rule: stated before measuring. The class sequence of a number is its digits in base three, the least
significant first: residue 0 ramified, 1 split, 2 inert. Two sequences are compared digit by digit from the
least significant, the first digit that differs deciding, and a sequence that ends is read as continuing with
zeros. The rule is the structural switch of entries 40 to 42 with one change and only one: **inside a count
block** the tie order is the class sequence of the candidate's **corpus frequency**, because inside the block
the count is the same for every candidate by definition and the frequency is the number that still differs
there; a class sequence that ties too leaves the vocabulary's index. The **frequency block keeps the index**,
because there the count is zero for every candidate and the class sequence of the count cannot discriminate.
The key is ten base-three digits packed least significant first into one integer, so one integer comparison
does the digit-by-digit order with the missing digits read as zeros; it is built once per word, outside the
loop, 1,441,444 bytes for the vocabulary. No threshold, no weight, no fitted constant. The switch with the
index tie and the count with its own index tie are recomputed beside it, in a function of their own, and the
two-level switch they print is the three-level switch of entry 41 number for number, because level 2 decides
nothing. Same sample as entries 20 to 43, on `main` `f75457a`.
Number: first, how often a tie can speak at all - the true word's count block holds **1** candidate at the
median of the 70 positions where the count exists, **9,931** at most, and it holds more than one candidate at
**33** of the 179 positions. The class tie-break changes the winner at **14 of the 179** positions, and of
those 14 the true word's rank moved **toward it at 12 and away at 16** over the 179 positions, counted with one
scale against the switch's own rank, which is the pair the run prints in `epsilon`'s tie line; the pair first
written here, 12 and 2, compared two different scales and is corrected against the run. Ranks: **count** top-1 **21**,
top-10 42, top-100 60, top-1000 87, mean **55,047.2**, median **1,342**. **Unigram floor** top-1 **4**,
top-10 14, top-100 50, top-1000 **96**, mean **19,155.6**, median **848**. **Switch, index tie** top-1 **22**,
top-10 **45**, top-100 **69**, top-1000 **105**, mean **16,055.2**, median **299**. **Switch, class tie**
top-1 **20**, top-10 **44**, top-100 **68**, top-1000 **105**, mean **16,055.9**, median **258**. Cost:
129,009,238 comparisons over the 179 positions, **720,722 comparisons and 1,441,444 operations per position**
- four passes over the vocabulary - in 0.4 s, with no division and no ratio in the loop.
Verdict: **the class sequence is not another way of writing the index, and it is a loss at the head for a gain
in the middle.** It is not a relabelling: it changes the winner at 14 of the 179 positions, and where it
speaks it moves the true word's rank toward it at 12 positions and away at 16 over the 179 positions, so it
does not help the true word more often than it hurts it. The help does not reach the top: top-1
falls by **2** (20 against 22), top-10 by 1 (44 against 45), top-100 by 1 (68 against 69), top-1000 is
unchanged at 105, and the mean is 0.7 worse (16,055.9 against 16,055.2); the one measure it wins is the
median, **258 against 299**, 41 ranks better. The block sizes say why. A tie can speak at only **33** of the
179 positions, and the positions where it speaks are the ones with the large blocks, where the true word is
deep in the order anyway: moving 12 of those closer does not put any of them on top, and the class order
moves the rank away at 16 positions against 12 toward, while top-1 falls by 2. So the class sequence is a
refinement that trades the head for the body, and the switch keeps the vocabulary's index as its tie-break.

### 45. The factorization signature of the count
Rule: stated before measuring. Every count is factored by trial division, which is enough because the largest
count in the rows is **9,526**. Every prime factor is classified by its residue modulo three: 1 split, 2
inert, and 3 the only prime that is ramified. The signature of a count is the multiset of its factors' classes
with their exponents, sorted and packed into one integer, so two counts share a signature exactly when they
share their factorization. Two levels are measured: every word's corpus frequency, **737 distinct values over
360,361 words**, and the count of the candidate after the context word at the 179 sample positions, grouped by
the true word's count signature, the rank inside a group being the count's own rank. **Nothing is ranked by
the signature in this entry**: it is measurement only. Same sample as entries 20 to 44, on `main` `f75457a`.
Number: the 737 distinct frequencies take **116 distinct signatures**; **67** of those signatures cover more
than one distinct frequency and the largest covers **73**. The largest groups: signature **33**, one inert
prime to the first power, covers **70** counts, every count that is a single prime congruent to 2 mod 3 (2, 5,
11, 17, 23, ...); signature **4385** covers **73**; signature **8481** covers **61**; signature **17**, one
split prime to the first power, covers **60** (7, 13, 19, 31, ...); signature **69921** covers **31**. So the
signature is not the count again and it does not separate counts: it is a many-to-one coarsening, 737 counts
onto 116 signatures, and every distinction it makes the count already made. At the 179 positions: 70 have a
count above zero and they take **21 distinct signatures**, 9 of which hold a single position. The medians:
count 1 (signature 0) **12** positions, median rank **40**; count 11 (signature 33) **11** positions, **14**;
count 3 (signature 1) **8** positions, **141**; count 4 (signature 34) **5** positions, **7**; count 15
(signature 289) 4 positions, **2**; count 7 (signature 17) 4 positions, **47**; count 704 (signature 8486) 4
positions, **1**; count 35 (signature 4385) 4 positions, **11**; count 310 (signature 1122593) 3 positions,
**3**; counts 32, 21 and 174, 2 positions each, medians **1**, **4** and **6**. Against the overall median of
the count, **1,342**.
Verdict: **the signature is the count in a coarser dress, and it cannot break a count tie at all.** The group
medians do move, from 1 to 141, so the grouping carries rank information - but what carries it is the count,
which fixes the group, and the median inside a group is the median of the count's own rank over those
positions. The decisive number is the tie block: the count holds more than one candidate at **33** of the 179
positions, and at **0** of those do two candidates in the block have different signatures, because the
signature is a function of the count and two candidates with the same count have the same factorization by
definition. So the factorization enters exactly where the count is blind and says nothing there: ordering by
the count and breaking ties by the signature is ordering by the count, because there is no tie the signature
can see. Entry 46 measures that combination and prints its numbers, but its outcome follows from this
definition, and this entry states it plainly: the factorization of the count is not a second opinion on the
count, it is a lossy copy of it.

### 46. The signature over every number of the representation
Rule: stated before measuring. The signature is built over every number of the representation: **the word's
own number**, which is the sum of its bytes and the first coordinate of the value part of its point set, so it
exists for a word whether or not that word was ever seen in a context; **the count** of the candidate after the
context word; and **the corpus frequency**. Each is factored by trial division, every prime classified by its
residue modulo three, and the signature is the multiset of class and exponent, sorted and packed into one
`u128`, fifteen slots at most. The count's factorization is **not** added, because inside a block of equal
counts it is the same for every candidate (entry 45) and across blocks the count itself already orders. The
test is the one that matters: the **109** positions where the true word is not in the row, reported apart from
the **70** where it is. Without the signature the fallback is the unigram floor; with it, the candidates
outside the row are ordered by the signature key, then by the frequency rank, then by the vocabulary's index.
Inside the row the count orders and the index breaks a tie, and the 70 are also measured with the signature
breaking the count block. Same sample as entries 20 to 45, on `main` `f75457a`.
Number: **1,405 distinct signatures** over 360,361 words, against **5,897 distinct word numbers** whose largest
is 14,679; the most slots one signature holds is 8, and the key packs fifteen; 5,765,776 bytes of keys. The
**109**: without the signature the median rank is **2,832** and top-1 1, top-10 3, top-100 13, top-1000 40;
with the signature the median rank is **329,976** and top-1 0, top-10 0, top-100 0, top-1000 **0**. The
signature moves the true word's rank at **109 of the 109**, toward it at **4** and away at **105**. The **70**:
the count's own median rank is **5** and top-1 **21**, top-10 42, top-100 56, top-1000 65; with the signature
breaking the count block the median is **6** and top-1 **20**, top-10 43, top-100 55, top-1000 65. Ranks over
all 179: **count** 21/42/60/87, mean 55,047.2, median 1,342; **floor** 4/14/50/96, 19,155.6, 848; **switch with
the frequency fallback** **22/45/69/105**, mean **16,055.2**, median **299**; **switch with the signature
fallback** 21/42/56/65, mean **178,763.9**, median **223,500**; **switch with the signature tie inside the
row** 21/46/68/105, mean 16,066.7, median 258. Cost: 258,018,476 comparisons over the 179 positions,
**1,441,444 comparisons and 1,441,444 operations per position**, four passes over the vocabulary, in 0.4 s.
Verdict: **the signature does not generalize, and it is not close.** In the 109 positions where the count has
nothing the frequency fallback puts the true word at a median rank of **2,832** and inside the top 1,000 at
**40** of them; the signature puts it at a median of **329,976** - 116 times worse - and inside the top 1,000 at
**0**, inside the top 100 at **0**. It moves the rank the wrong way at **105 of 109**. The reason is the number
it is built on: the word's own number is the sum of its bytes, which is a property of the word's shape, and
**5,897 distinct word numbers** collapse into signatures of which there are **1,405** in the whole vocabulary,
so about 256 words share a signature and the order the signature induces has nothing to do with how often a
word is used. That is the same wall the shape has hit all night: the epsilon shape, the tensor, the triangles
and the layer stacks (entries 20 to 28) all lost to the count, and the factorization of the shape is another
form of the shape. Inside the row the signature tie loses too: top-1 **20 against 21**, median **6 against 5**,
with top-10 43 against 42 and top-100 55 against 56 the only places it is ahead. So the signature is not a
second opinion on any number of the representation; where the count is blind it is blind as well.

### 47. The count as a dual number: the slope breaks the tie
Rule: stated before measuring. The count is carried as a **dual number**: the count is the **value part** and the
**slope** is the **epsilon part**, the slope being the candidate's count in the last tenth of the corpus over
its count over the whole corpus, with the last hundredth measured beside it. A candidate whose count in the
window is **zero has a slope of zero** and comes below every candidate whose window count is above zero, and
the zero-slope candidates among themselves keep the vocabulary's index. The denominator is the word's
frequency, floored at one so a word with no occurrences cannot divide by zero, and the floor never fires. Two
slopes are compared by **cross multiplication**, the window count of one times the frequency of the other, with
no division anywhere. The order is the count, then the slope, then the index. The rule is the switch of
entries 40 to 42 read below the row, with the count and the slope as one number; the index tie and the class
tie of entry 44 are recomputed beside it. Same sample as entries 20 to 46, on `main` `f75457a`.
Number: the corpus is **2,102,362** words; the last tenth holds **210,236** words and **55,988** distinct, the
last hundredth **21,023** words and **8,796** distinct. The true word's count block holds more than one
candidate at **33** of the 179 positions; the winner changes against the index tie at **14** of the 179 for the
class tie-break, **9** for the tenth slope and **7** for the hundredth slope. Over all 179 positions the true
word's rank moves toward it at **12** and away at **16** for the class tie, toward at **15** and away at **8**
for the tenth slope, toward at **10** and away at **14** for the hundredth slope. Ranks: **index tie**
**22/45/69/105**, mean **16,055.2**, median **299**; **class tie** **20/44/68/105**, mean 16,055.9, median
**258**; **tenth slope** 21/**45**/**71**/105, mean **16,005.1**, median **258**; **hundredth slope**
**23**/**46**/69/105, mean 16,058.4, median 299. Cost: 387,027,714 comparisons over the 179 positions,
**2,162,166 comparisons and 2,162,166 operations per position**, six passes over the vocabulary, in 0.4 s.
Verdict: **the epsilon orders the tie block best of the three, and the window decides where it wins.** The
tenth window wins the body: top-100 **71** against the index's 69 and the class's 68, the mean **16,005.1**
against 16,055.2 and 16,055.9 (50 and 51 ranks better), and it ties the class at the median, **258** against
the index's 299 (41 ranks better); it loses the head by one position, 21 against 22. The hundredth window wins
the head: top-1 **23** against the index's 22 and the class's 20, top-10 **46** against 45 and 44, but it is the
index's equal at top-100 (69) and at the median (299) and 3.2 ranks worse on the mean. The class tie is
dominated: it loses the head by 2 and 1 and only ties the tenth window's median. The direction counts agree
with that reading: the tenth slope moves the true word's rank toward it at **15** positions against **8** away,
the class at 12 against 16, the hundredth at 10 against 14. The honest qualification: the tie can speak at only
33 of the 179 positions, and the head moves by **one position**, which on this sample is not a verdict; the
mean and the top-100 moves are the solid part of the result. So of the three orders, the tie block is best
ordered by the **epsilon part**, and the tenth window is the better of the two slopes.

### 48. The character level: the letters are free
Rule: stated before measuring. The vocabulary is every distinct character of the corpus, diacritics counted as
separate characters and the space a character like any other. The count is the count of the character after the
previous character, kept as a dense matrix. The unigram floor orders the characters by how often they appear in
the corpus. The rule is the two-regime switch of entries 40 to 42 read below the row: a character that appears
in the previous character's row at all is ranked by its count rank, and a character that does not appear in the
row is ranked by its frequency rank, below every character that is in the row. **Every number here is a
character number**: the ranks are among the characters and chance is one over the character vocabulary, not one
over the words, and none of these numbers is comparable with the word numbers of entries 20 to 47. Sampled every
50th character of the eval text from the first, the first character excluded, and only those whose previous
character and true character are both in the vocabulary. Generation is the hard argmax of the count row, no
sampling, no smoothing and no cleanup. Built on `main` `3efc1a7` plus entries 46 and 47.
Number: **117 distinct characters** over **13,150,019** characters of corpus; the most frequent is the space at
**2,080,938**, the least frequent is the apostrophe at **1**; chance is **1 in 117**. **3,362** non-zero pairs
over the 117 characters, 54,756 bytes as a dense matrix. The sample is **1,109 positions**, none skipped, and
the row decides **all 1,109** of them: the frequency regime decides **0**, so at this level the switch is the
count, number for number. **Count** top-1 **240 of 1,109**, top-10 **807**, top-100 **1,109** - the whole
vocabulary - mean rank **8.3**, median **5**. **Unigram floor** top-1 **226**, top-10 **666**, top-100 1,109,
mean **12.0**, median **6**. **Switch** 240/807/1,109, mean 8.3, median 5, identical to the count. Cost:
389,259 comparisons over the 1,109 positions, **351 comparisons and 351 operations per position**, three passes
over the 117 characters, 0.0 s.
Generation, printed verbatim, 200 characters from each of three starting points - the space, the character of
frequency rank 12 and the character of frequency rank 59:
```
from the space:  الَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَا
from the tenth:  ه الَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَ
from the middle: آخَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَالَال
```
Words: the first start produces **1** token and **0** of them are words of the corpus; the second produces
**2** tokens and **1** of them, `ه`; the third **1** token and **0**. So **4** tokens in all and **1** of them
is a word the corpus has, and that one is the single letter `ه`, which the corpus holds as a standalone token.
Verdict: **at the character level the hard argmax does not build words.** All three starting points fall into
the same three-character cycle, `ا` then `ل` then the fatha, and stay in it for the whole 200 characters: the
first two outputs are the same string with a different opening, and the third enters the same cycle after two
characters. The transitions are learned - top-1 **240 of 1,109** against the floor's 226 and chance 1 in 117,
and top-10 **807** against 666 - but the pick is a cycle, because the argmax of the count row is a deterministic
map from a character to a character, and every deterministic map on 117 characters ends in a cycle; the text
is that cycle repeated, not a sentence. So the generated text contains **no real Arabic word**: the only token
the corpus knows is the single letter `ه`, and the rest of the output is `الَالَالَا` over and over. The row
also adds less than it did at the word level: 14 positions at top-1 (240 against 226) and 141 at top-10 (807
against 666), against a chance of 1 in 117, so most of the character-level accuracy is the frequency alone.
The second regime never fires here - 0 of 1,109 - because with 3,362 non-zero pairs over 117 characters the
previous character's row is never empty, so the switch has nothing to add at this level.

### 49. The cleanup: three parts and nothing else
Rule: the code is stripped to the three parts the line needs and every experiment that lost is deleted. Kept:
the **encoder** (text to numbers: `point_of_char` and `word_points`), the **heart** (the count matrix, the
frequency table and the two-regime rule, the rule itself in one definition, `two_regime_rank`), and the
**decoder** (`decode_word`, driven by the `roundtrip` command). Deleted: the ring and the dual arithmetic, the
spiral, the set operations, the chamfer distance and its tests, the checks module, the plain counts module, the
scaling curve, the trigram table, the loop of base three, the class tie-break, the factorization signature, the
generalized signature, the slope and the epsilon tie, the character level and its generation, the confidence, the
integer square root, the power-law fit, the ten-word overlap, the word hash, and the word generation. The log
keeps every one of them with its numbers; the code keeps only what won. Built on `main` `0b3f2b2`.
Number: **3,529 lines before, 501 after: 3,028 lines deleted, 86 per cent of the file.** Where they were: the
ring and the dual arithmetic with their tests **167** lines, the representation's spiral, set operations and
chamfer **272**, the chamfer's tests **51**, the old representation tests **96**, the checks module **257**, the
plain counts module **220**, and the model's experiments **2,457**, the character level's 203 of them - and
**250** of those lines survived as the heart. Tests: **15 before, 3 after**, and each of the three protects one
part: `a_point_returns_its_character_and_its_position` protects the encoder (a point carries the character's
number and its place, and decodes back to the character); `a_word_comes_back_from_its_points` protects the
decoder (a whole word, one with a doubled character and one with a diacritic, comes back from its points);
`the_row_is_ranked_above_the_frequency` protects the heart (the two regimes on a hand-built row: the count
inside the row, the frequency outside it below the row, one number). The reproduced numbers, from the cleaned
build on the same slice: **switch top-1 22, top-10 45, top-100 69, top-1000 105, mean 16,055.2, median 299** -
entry 40's numbers, number for number; the count **21/42/60/87**, mean 55,047.2, median 1,342 and the floor
**4/14/50/96**, 19,155.6, 848 are unchanged too, and the split is **70** in the row and **109** outside, **27**
empty rows, the count better than the floor at **64** inside the row and worse at **94** outside. The round trip:
**2,102,362 words** of the corpus, **2,102,362 came back exactly**. Cost: 193,513,857 comparisons over the 179
positions, **1,081,083 comparisons and operations per position**, three passes over the vocabulary, 0.3 s.
Verdict: **the winning rule is 501 lines and the losing experiments were 3,028** - 86 per cent of the file was
measurement that answered a question and was then answered. Nothing is lost from the record: the log holds every
number with the slice it was measured on, so a later reader can rebuild any experiment from its entry. What is
left is the three parts and the two commands that drive them, and the cleaned build gives the winning rule's
numbers exactly, which is the check that the deletion took nothing the rule needs.

### 50. Inside the matrix: the count against independence, and Kneser-Ney on the same cells
Rule: stated before measuring. The matrix is the count of the candidate after the previous word: **360,361 rows**
that appeared, **360,361 columns**, **1,235,743 non-zero cells**. Independence predicts a cell at the row's total
times the column's total over the corpus's words, so the difference between the count and that prediction is what
the pair carries beyond its two margins. Two distributions are measured on it, both with every number taken from
the cells. The first is the **count plus the prediction**, over twice the row's total times the corpus's words,
and a row with no cells falls back to the column's mass. The second is **Kneser-Ney**: the count discounted by
`D` over the row's total, plus the discount times the row's continuation count over the row's total times the
**continuation share** of the column, the continuation count of a column being the number of rows with a non-zero
cell in it and not the column's total, and `D` being the cells seen once over the cells seen once plus twice the
cells seen twice. The rank is by the same probability, multiplied through so the comparison is between integers.
Same slice, eval, seed and the same 179 positions, on `main` `f2e584b`.
Number: **253,332 rows hold a single cell**, the median row holds **1** cell and the longest **12,468**; the
median column total is **1** and the largest is **28,554**, the column `من`. The true word's count is **above**
what independence predicts at **70** of the 179 positions, **below** at **82** and **equal** at **27**, and the
70 above are exactly the 70 positions where the true word is in the row at all. **Count plus the prediction**:
**11.8741** bits per word, top-1 **23 of 179**, top-10 47, top-100 68, top-1000 105, mean rank **16,042.7**,
median **333**. **Kneser-Ney**: 1,048,621 cells seen once and 100,594 seen twice, so **D = 0.839025** = 1,048,621
over 1,249,809, and the continuation total is 1,235,743; it gives **11.5297** bits per word, top-1 **21 of 179**,
top-10 47, top-100 **76**, top-1000 **107**, mean rank **18,616.2**, median **234**.
Verdict: **the count-plus-prediction formula is PMI in another dress, so no re-ordering of the same cells can add
anything.** The probability is `(c·N + R·C)/(2·R·N)` and PMI is `log2(c·N/(R·C))`, a monotone function of the
same two numbers, so the order the formula induces is the order the counts already had: the gain can only come
from **changing the counts, cutting a rank, or removing the noise of the small counts**, and not from rewriting
the same cell into another form. Kneser-Ney does the first of those three - it changes the count, discounting it
and giving the discounted mass back through the continuation counts - and it is the one that moved the number:
**11.5297 against 11.8741**, 0.3444 bits better, and 1.6459 better than the unigram floor's 13.1756. It pays at
the head - top-1 21 against 23 - and it wins the body: the median 234 against 333, top-100 76 against 68 and
top-1000 107 against 105, while the mean is worse, 18,616.2 against 16,042.7. So on this slice the discounted
counts are the better distribution and the undiscounted ones are the better picker, and the two are different
questions.

### 53. Clifford on the plane, and the counter at every order
Rule: stated before measuring. **The plane.** A word's point is the sum of its characters' numbers and the sum of
their places, both integers, which is the plane the encoder already puts the words on; two points give the dot and
the wedge, the geometric product is the two together, and three points give the triangle's doubled area as the
determinant, unhalved so nothing is rounded. Each is used three ways - as an ordering in both directions, as the
count's tie-breaker, and as a filter the count's mass is restricted to and renormalised over - against the
two-word chain of entry 52. **The code for this is not kept**: the idea is closed, and what stays is the number.
**The counter.** The same corpus and the same eval at every order the counter can take, with what the order
costs, and beside it the floor: the eval counted on one half and read on the other, which is the price a counting
model trained on half this text pays on the other half, a context the training half never repeats being counted
as unanswerable. Same slice, eval and seed; main `229f3b6`.
Number: **the plane.** 360,361 words take **12,942 distinct points**, 28 words a point; the largest first
coordinate is 62,490 and the largest second 1,081. Of the 179 positions **118** have all three context words in
the vocabulary and every geometry number is on those 118, where the count reads **10.8139** bits, top-1 **19**,
top-100 **57**, median **140**. Alone, largest first: medians **331,423** for the dot, **256,222** for the wedge,
**331,423** for the geometric product and **268,398** for the area, with **0** of 118 in the top 1,000 for all four.
Alone, smallest first: the dot's median **29,424** with 3 in the top 1,000, the wedge's **106,855** with 1 in the top
10 and 2 in the top 100, the area's **91,315** with 1 in the top 10, 2 in the top 100 and 5 in the top 1,000, and the
geometric product with the wedge ascending **331,423**. As the count's tie-breaker all eight orderings leave it at
10.8139, 19, 57, 140 exactly. As a filter the descending set keeps the true word at 118 of 118 for the dot with
**10.8143** bits, 117 for the wedge with 10.8615, 117 for the geometric product with 10.8615 and 115 for the area
with 10.9081 - all worse than 10.8139 - and the ascending filters keep it at **0**, 1, 0 and 3 of 118. The wedge is
zero for **1** of the 118 true words, the dot for 0, the area for 3, and for **191.8 of the 360,361** candidates at
every position. Cost: **6,846,859** operations a position for the three scores and one ordering and **12,609,589**
for the eight with their tie-breakers and filters, against 5,762,730 for the count. **The counter**, on 100,000
eval bytes that are **55,488 characters**, 1.8022 bytes a character: order 3 **2.1655** bits a byte and **3.9026**
a character, 9,188 contexts, 40,928 entries, 407,703 bytes of table, 12.72 operations a byte; order 4 1.8714 and
3.3726, 40,929, 130,489, 1,363,364, 11.45; order 5 1.7243 and 3.1075, 130,490, 337,465, 3,831,220, 10.85; order 6
1.5761 and 2.8405, 337,466, 727,509, 9,093,056, 10.42; order 7 1.5283 and 2.7543, 727,510, 1,470,248, 19,047,455,
10.28; **order 8 1.5004 and 2.7040**, 1,470,249, 2,438,126, 35,770,669, 9.92; order 10 **1.5602** and 2.8118,
3,708,864, 5,110,197, 84,948,864, 9.64; order 12 **1.6873** and 3.0409, 6,572,748, 8,015,887, 145,299,458, 9.48;
order 16 **1.9475** and 3.5097, 11,682,723, 12,653,119, 250,245,218, 9.35. The table's cap was taken out of the
code: it grows to the corpus's own contexts and the only bound is the machine's available memory, read at the
start of the run, so an order that would not fit is refused with the number of contexts it needs and is never
priced. Nothing was refused at this size: 11,682,723 contexts and 250,245,218 bytes at order 16.
Verdict: **the geometry is not a predictor.** 28 words share every point, so the dot and the wedge cannot separate
them and no ordering built on them ranks a word the count does not already rank: the best of the eight is 210
times worse on the median, and finds the true word in the top 1,000 three times where the count finds it in the
top 100 fifty-seven times. As a tie-breaker it is invisible because the count's probabilities have no exact ties
to break, and as a filter it can only cost, because the kept set is renormalised upward. The one thing that was
not obvious is the direction: the dot ascending is 11 times better than the dot descending on the median, 29,424
against 331,423, so the next word sits near the context's line - and near is still 29,424th. **The counter's best order is eight, and deeper is
worse, not capped**: 1.5004 at eight, 1.5602 at ten, 1.6873 at twelve, 1.9475 at sixteen, with the table growing
as the data demands and no refusal anywhere - the price rises because the rows thin out and the discount is one
fixed share of every row, so a row of one cell escapes most of its mass. **The floor that was measured with a
context the training half never repeats counted as unanswerable falls with the order for the wrong reason - the
answerable share shrinks - and nothing is built on it.**

### 54. The word model on the whole eval, and what the coverage costs
Rule: stated before measuring. The two-word chain of entry 52, unchanged, on **every** position of the eval that has
two words before it and whose own word is in the vocabulary: no sampling, no every-fiftieth. The price is reported
three ways, because the counter of entry 53 is measured on bytes and this is measured on words: bits a word, bits a
byte, and the number of positions it is a number about. Same slice, eval and seed; main `f1722f6`.
Number: **6,743 positions measured** out of 10,098 words in the eval; **2,022** have a word of their context outside
the vocabulary and **1,331** have their own word outside it. The eval is 100,000 bytes over 10,098 words, **9.9030**
bytes a word. **11.3525 bits a word**, **1.1464 bits a byte**, top-1 **842 of 6,743**, top-10 1,880, top-100 3,138,
median rank **156**. Cost: 4,859,935,359 operations over the run, **720,738** a position, 5.5 s.
Verdict: **the word model is ahead of the counter on the bytes it covers and behind it on the bytes it does not.**
1.1464 bits a byte against the counter's 1.5004 is 0.3540 better, but it is a number about 67 per cent of the eval's
words: the third that has no in-vocabulary context or word is not in it at all. Priced at the eight bits a byte of
no model at all, the same model over the whole eval reads **3.43** bits a byte, which is worse than the counter.
**The one number that compares the two has to be over the same coverage, and it is not measured yet.**

### 55. The cleanup: the tree keeps the three parts and the four measurements
Rule: every number that was in the tree is in the log before the code that printed it is deleted. The tree keeps the
encoder, the heart and the decoder, and the four measurements whose numbers the log's current state quotes: `matrix`,
`kn`, `chain` and `dims`. Everything else goes: the byte counter, the crawler and its transport, the corpus
fixtures, and every command that was an experiment rather than a part - `entropy`, `conditions`, `inequalities`,
`parts`, `blend`, `counted`, and the helpers only they used (`trigram_table`, `trigram_row`, `level_of`,
`available_memory`, `distinct_windows`). `roundtrip` stays: it is the encoder's own driver, and without it the
encoder has nothing that calls it.
Number: **6,125 lines before, 1,377 after: 4,748 lines deleted, 77.5 per cent of the tree.** By file: `counter.rs`
1,595 lines, `crawl.rs` 778, `html.rs` 678, `fetch.rs` 474, `train.rs` 99, and the binary 2,485 down to 1,375, with
`lib.rs` from 17 to 2. The 26 tests of the counter went with it; the binary's 3 tests stay and pass. The commands
that remain print their numbers unchanged: `kn` 11.5297 with top-1 21, `chain` 11.5297 and 11.4211, `dims` 11.5297,
11.4211 and 11.4130, `matrix`'s cells 1,235,743 with 1,048,621 seen once and 100,594 seen twice, and `run`'s switch
22/45/69/105 with mean 16,055.2 and median 299. `STREAM_CAP` appears nowhere in the tree.
Verdict: **the tree is the three parts and the measurements that carry the current numbers, and nothing else.** What
was deleted is not lost: every number it printed is in this log with the slice, the eval and the seed it was measured
under, so any of it can be rebuilt from its entry. The one thing the deletion costs is the counter's ladder as a
command: entry 53 holds its numbers, and printing them again means rebuilding the counter from that entry.


### 56. The whole eval under one rule, and the price of the spaces
Rule: stated before measuring. Every one of the eval's words priced under one rule, so the number can stand beside
the counter's bits a byte: a word with two words of context and its own word in the vocabulary is priced by the
two-word chain of entry 52; a word in the vocabulary whose context is not is priced by its frequency over the
corpus's words; a word the vocabulary does not hold is priced character by character out of the corpus's character
counts; and every space is priced the same way, out of the corpus's count of the space. No constant anywhere: every
price is a count over a total from the corpus. Same slice, eval and seed; main `f1722f68`.
Number: **10,098 words**: **6,743 by the chain at 76,550.2 bits**, **2,024 by the frequency at 26,560.9**, **1,331
by their characters at 49,192.5**, and the **10,097 spaces at 26,831.8 bits**. The whole eval: **179,135.5 bits over
100,000 bytes, 1.7914 bits a byte and 17.7397 bits a word**, in 3.5 s.
Verdict: **on the same bytes the counter wins, and the spaces are most of the reason.** 1.7914 against the counter's
1.5004 is 0.2910 worse for the word model. The spaces alone are 26,831.8 bits, 0.2683 of the 1.7914 - 2.66 bits a
space - because the corpus's character counts put a space at one chance in eleven, while a byte counter that has
seen the last eight bytes pays almost nothing for the space before a word it is about to name. The word model is not
losing on the words it prices: 6,743 words at 11.35 bits each is the 1.1464 of entry 54, better than the counter's
rate. It loses on the boundary between the words, which it does not model at all.


### 57. The boundary inside the symbol
Rule: stated before measuring. The symbol is the word and the separator that follows it, so no separator stands outside
the model. The word is priced exactly as in entry 56; the separator is priced from how often that word was followed by
each separator the corpus uses, and from the corpus's own separator counts when the word is not held. The separators are
measured, not assumed: the corpus and the eval are scanned for what stands between one word and the next.
Number: the separator has **exactly two values** in both texts, one space or one newline, one byte each: **2,080,937
spaces and 21,424 newlines** in the corpus, **10,049 and 48** in the eval, 2,102,361 and 10,097 separators. From the
corpus's counts a space costs **0.01476** bits and a newline **6.6167**, so the eval's separators cost **465.9** bits
where entry 56 charged 26,831.8 for them. The words are entry 56's **152,303.4** bits (76,550.2 by the chain, 26,560.9
by the frequency, 49,192.5 by their characters). The whole eval: **152,769.3 bits over 100,000 bytes, 1.5277 bits a
byte**, 15.1330 bits a symbol. The symbols are the vocabulary's 360,361 words, each with the two separators, of which
the ones that occur are the words and the words that end a line; the separator costs one count of each kind per word,
360,361 pairs of counts; the tables are the chain's 1,235,743 and 1,669,327 cells, 2,905,070 cells, 23.2 MB as pairs
of four-byte numbers; the work is the chain's 720,738 operations a word, **72,779 a byte** at 9.9030 bytes a word.
Verdict: **folding the boundary into the symbol takes the word model from 1.7914 to 1.5277 bits a byte, and the counter
is still ahead - by 0.0273.** The whole of the 0.2910 gap that entry 56 measured was the separators being priced as if
they were letters; priced as what they are, a single bit of information between two words, they cost 0.0047 bits a byte
and the two models are within two per cent of each other on the same 100,000 bytes. **The word model is no longer losing
on the boundary. What is left is the two thirds of the words it prices at 11.35 bits and the counter's eight bytes of
context pricing the same text at 1.5004 without knowing what a word is.**


### 58. The bit as the symbol
Rule: stated before measuring. The alphabet is two, the context is the last `order` bits of the text read from the most
significant bit of each byte, and the matrix's rows are the contexts with two columns. Two prices are measured on the
same tables: the count against what independence predicts, `(c·N + R·C)/(2·R·N)` as in entry 50, and the discounted
count, the count minus a discount measured on that level's own cells with the removed mass given back through the bit's
own share. A context the corpus does not hold is priced by the bit's share. The table grows to the corpus's contexts and
is bounded only by the machine's memory. Same slice, eval and seed; main `7b06f49`.
Number: the count against independence: order 8 **5.5153**, 16 **4.6511**, 24 **4.5080**, 32 **4.3919**, 40 **4.2644**,
48 **4.1915**, 64 **4.2148**. The discounted count on the same tables: order 8 4.1162 with the discount degenerate at
**1.000000** (no cell of that level is seen twice, so the number is not to be trusted), 16 **2.4797** at 0.473034, 24
**2.2189** at 0.479109, 32 **2.0232** at 0.537713, 40 **1.7936** at 0.575961, 48 **1.6893** at 0.601687, 64 **1.8733**
at 0.622891. Contexts and table: 255 at order 8, 12,097 at 16, 90,951 at 24, 357,474 at 32, 1,113,064 at 40, 2,747,075
at 48 and 11,939,549 at 64, which at sixty-four bytes a row is 16,320, 774,208, 5,820,864, 22,878,336, 71,236,096,
175,812,800 and 764,131,136 bytes. The whole corpus is counted at every order. The work is six operations a bit, **48 a
byte**, at every order.
Verdict: **the formula was the ceiling, and the symbol is not the limit.** On the same table the count against
independence loses more than a bit a bit: 4.3919 against 2.0232 at thirty-two bits, because with an alphabet of two the
formula's answer for a row that always saw the same bit is `(1 + C/N)/2`, which costs a whole bit for a bit that is
certain. The discounted count reaches **1.6893** at forty-eight bits and turns back at sixty-four, where the rows thin
to one cell each. **The counter still wins: 1.5004 with 35,770,669 bytes against 1.6893 with 175,812,800** - 0.1889
better for 4.9 times less table and 4.8 times fewer operations. The reason is counted, not argued: a byte keeps its
eight bits in one row, so the counts pile up eight times faster on the same data, and a row that has seen a million
bytes can say what a row of bits seen once cannot.


### 59. The alphabet of the corpus, and the point that had nothing to break
Rule: stated before measuring. The symbols are the corpus's distinct characters, 117 of them; the rows are the symbols
and the columns are the symbols after them. Two prices from inside the matrix: the count against what independence
predicts, and the discounted count with the removed mass given back through the symbol's own share. Each symbol takes a
point on the plane out of its own code's bits - the even bits are the value part, the odd bits the coefficient, and the
number of one bits the epsilon part - and the point is used only to order candidates the count cannot separate: the
closer to the context's point first, then the smaller epsilon, then the vocabulary's index. Nothing is written but the
base two the bits are read in. Same slice, eval and seed; main `7b06f49`.
Number: **117 symbols and 117 distinct points**, so the construction loses nothing. **117 rows, 3,362 non-zero cells of
13,689**, the densest row holding **92** cells, the row of the space. The count against independence reads **4.3566
bits a character and 2.4174 bits a byte**; the discounted count reads **4.1711 bits a character and 2.3145 bits a
byte**, top-1 **11,558 of 55,486**, median rank **5**.
Verdict: **the point is inert here, and the reason is exact.** **0 of 55,486 positions** had a tie block holding the
true symbol, so the tie-breaker broke **0** of them: the count's probabilities with 117 symbols never come out exactly
equal, so there is nothing for a tie-breaker to order. This is entry 23's finding about the epsilon and entry 53's about
the geometry, from the third side: a tie-breaker can only matter where the count ties, and the count does not tie. The
price itself is the worst of the three models measured so far - 2.3145 against the word model's 1.5277 and the
counter's 1.5004 - because a row here holds one symbol of context and nothing more.

### 60. The whole corpus through the encoder and back, byte for byte
Rule: stated before measuring. One command, `symbols_roundtrip`: the corpus is read once and every character in it
becomes a symbol, discovered from the text and nothing written by hand; each symbol gets its point in the ring out of
the bits of its own code; the text is encoded as its sequence of symbols and decoded back; the bytes are then compared
one by one. A symbol carries a combining mark when its code falls in the diacritic range measured in the corpus,
U+0610 to U+061A and U+064B to U+065F, and the count is of mark runs, so a letter carrying two marks counts once.
Same slice, eval and seed; main `f28370f`.
Number: **117 symbols discovered from 13,150,019 characters**, and **2,249,249 characters carry a combining mark**,
17.10 per cent of the corpus. The round trip: **23,900,000 bytes in, 23,900,000 bytes out, 0 differences, the first at
none**, **0 points had no character**, in 0.6 seconds.
Verdict: **the encoder and the decoder lose nothing on the whole corpus.** The alphabet is discovered from the bytes
and not written down, the points are built out of the codes' own bits, and 23,900,000 bytes come back identical, so
nothing the counts in entries 53 to 59 were measured on is lost in the representation. The marks: 2,415,497 diacritic
occurrences sit on 2,249,249 letters, so **166,248 marks sit second on a letter already marked** - the composite symbol
is a letter and its marks, and it is 17.10 per cent of the corpus's characters.

### 61. The stack of contexts on the symbol: deeper is worse, and the escape bill is why
Rule: stated before measuring. Rows for every context length from one symbol to four, counted in one pass; the longest
row that holds the context is the one used; a row prices its own symbols by their counts and escapes with its own
distinct symbols over twice its own total, `n_d/(2·n_t)`, which is the escape the user named; the escaped mass goes to
the next shorter row and level zero is the symbol's own frequency. With exclusion the symbols a longer row already saw
are taken out of the shorter row before it is priced. Every count and every comparison is an integer and a rank is
never a ratio; the price of a position is the sum of the levels' own logarithms, one logarithm a level, which is the
measurement and not the scoring. Same slice, eval and seed; main `dbc915d5`.
Number: the levels, as rows, cells and bytes - 1 symbol of context: **117 rows, 3,362 cells, 42,684 bytes**; 2:
3,362 rows, 51,981 cells, 691,012 bytes; 3: 51,981 rows, 332,078 cells, 5,024,556 bytes; 4: 332,078 rows, 1,116,956
cells, 20,045,032 bytes. The price without exclusion - order 1: **4.1711 bits a character, 2.3145 a byte**, top-1
11,558 of 55,486, median rank 5; order 2: **6.5131 / 3.6140**, top-1 8,943, median 8; order 3: **6.9556 / 3.8595**,
top-1 10,543, median 6; order 4: **7.6009 / 4.2176**, top-1 11,253, median 6. With exclusion - order 2: 6.3053 /
3.4987; order 3: 6.9218 / 3.8408; order 4: **7.7580 / 4.3048**, the same top-1 and the same median. Where the bits go at
order 4: the hits are 263,809 bits and the escapes **157,914 bits, 2.85 bits a character**; the hits by the level that
made them are 38,790.6 at level 1, 98,939.7 at level 2, 95,044.9 at level 3 and 31,033.8 at level 4, and the escape
bill is 46,223.9, 59,264.2 and 52,426.3 at levels 2, 3 and 4. Level zero priced nothing: every position found a row.
Verdict: **every level added makes the price worse, and the escape bill is the reason.** The one-level stack
reproduces entry 59 exactly - 4.1711 a character, 2.3145 a byte, top-1 11,558, median 5 - so the machinery is the
same model at one level and the difference is the levels. Adding a level buys cheaper hits only where the row is
sharp, and here a deeper row is almost all singletons, so the escape takes half the row's mass away from its counts
(a hit at level 2 costs 5.68 bits against level 1's 3.90) and every position that misses at a level pays for the
escape before it can reach the row that holds it. **The best the stack reaches is 4.1711 bits a character, and the
counter's 1.5004 bits a byte is 2.7045 a character at this eval's 1.8022 bytes a character, so the stack is 1.47 bits
a character above it.** One eval character of 55,488 is outside the corpus's alphabet and is not priced.

### 62. The tree after the cut: 772 lines, and the encoder, the heart and the decoder
Rule: the user's order - the old out, and the three parts kept. Removed with their helpers: `matrix`, `kn`, `dims`,
`chain`, `full`, `bits`, the old word `roundtrip`, and the old default `run` with the two-regime word
model behind it; and with them `level_contract`, `print_rank`, `count_model`, `Counts`, `available_memory`,
`two_regime_rank` with its test, `SAMPLE`, `words_of`, and the word-level encoder and decoder `point_of_char`,
`word_points`, `decode_word` and `DualPoint`. What stays is the symbol encoder `symbol_point`, the symbol decoder
`symbol_of_point`, the heart `symbol_stack`, the round trip `symbol_roundtrip`, and `texts` and `sha256` that every
number carries.
Number: **2,081 lines before, 772 after, 1,309 deleted**; `src/lib.rs` 2. Two commands are left,
`symbols_roundtrip` and `stack`, and an unknown command prints them and exits. The round trip now runs through the
encoder and the decoder that stay, and still reads **23,900,000 bytes in, 23,900,000 bytes out, 0 differences, the
first at none, 0 points had no character**, in 0.5 s; the stack's numbers did not move: order 4 is 7.6009 bits a
character and 4.2176 a byte, with and without exclusion as entry 61 has them. Build clean, `clippy -D warnings` clean
on all targets, one test green - a symbol comes back from its own point, with the epsilon counting the one bits.
Verdict: **the tree is the three parts and nothing else, and every number the log carries still prints.** Nothing that
the log measured was deleted from the log: the word model's numbers stay in entries 1 to 57 as the reference they were
declared to be.

### 63. The depth priced by the discount, and the escape ratio: depth four is the best at 2.7213 bits a character
Rule: stated before measuring. The rows are the ones entry 61 built, but each depth is priced **alone** and not as a
stack: by entry 59's rule, the discounted count on that depth's own cells, the discount measured on those cells, the
removed mass given back through the symbol's own share, and a context no row holds falls to the symbol's share. Then,
separately, entry 61's stack with the escape ratio changed from `n_d/(2·n_t)` to `n_d/n_t`, at depths two and three,
with and without exclusion. Same slice, eval and seed; main `dbc915d5`.
Number: each depth alone, by the discount, as bits a character, bits a byte, top-1, median and table - depth 1:
**4.1711 / 2.3145**, top-1 11,558 of 55,486, median 5, 43,152 bytes; depth 2: **3.3911 / 1.8817**, top-1 18,934,
median 3, 704,460 bytes; depth 3: **2.8508 / 1.5818**, top-1 24,664, median 2, 5,232,480 bytes; depth 4: **2.7213 /
1.5100**, top-1 27,025, median 2, 21,373,344 bytes; depth 5: **2.8591 / 1.5865**, top-1 27,611, median 2, 55,484,028
bytes. The discounts those depths measured are 0.4809, 0.5014, 0.5521, 0.6047 and 0.6669, and the positions that fell
back to the symbol's share are 0, 0, 38, 451 and 2,499. The escape ratio, without exclusion and with it - `n_d/(2·n_t)`:
6.5131 / 3.6140 and 6.9556 / 3.8595 at depths two and three, 6.3053 and 6.9218 with exclusion; `n_d/n_t`: **6.3354 /
3.5154** and **6.5598 / 3.6399**, 6.1276 and 6.5260 with exclusion.
Verdict: **the depth pays when it is priced by the discount and not by an escape.** Every level from one to four lowers
the price - 4.1711, 3.3911, 2.8508, 2.7213 bits a character - and depth five turns back up at 2.8591, so four symbols
of context is where this corpus stops paying: 1,116,956 cells over 332,078 rows, 21,373,344 bytes, and 451 positions
that fall back. The escape ratio is not the fix: halving the escape's denominator is worth 0.18 bits a character at
depth two and 0.40 at depth three, and both stay far above the discount's 3.3911 and 2.8508. **Depth four by the
discount reads 2.7213 bits a character and 1.5100 bits a byte against the counter's 1.5004 a byte, which is 2.7045 a
character: 0.0096 bits a byte above the counter, on a table of 21,373,344 bytes against the counter's 35,770,669.**
On the objective, J = H·N + 8·V over the eval's 100,000 bytes: 1.5100 × 100,000 + 8 × 21,373,344 = **171,137,752**
against the counter's 1.5004 × 100,000 + 8 × 35,770,669 = **286,315,392**.

### 64. The model is the depth, and the last bits are in the tail
Rule: stated before measuring. The user's order - `depth` is the model in the tree and `stack` is out once its numbers
were recorded in entry 61 - and then the question of where the counter's lead comes from, answered by printing the ten
most expensive positions at depth 4 and what each one is: the symbol, whether its row held it, how often the row was
seen, how many distinct symbols the row holds, and how often the symbol appears in the corpus. The same slice, eval and
seed; main `dbc915d5`.
Number: the tree is **509 lines** (934 before this entry): `depth` is the default command and the only model,
`symbols_roundtrip` beside it, and `stack` and `alphabet` are out with their helpers. At depth 4 the eval's whole price
is **150,987.7 bits** over 55,483 positions, and the ten worst are **199.3 bits**, 0.13 per cent of it:
position 20618 the symbol `]` at 21.6257 bits, its row seen 2,641 times with 50 distinct symbols and the count 0;
23448 `]` 20.9831, row 203, 6 distinct, count 0; 1204 `!` 20.2673, row 1,633, 21 distinct, count 0; 22638 `/` 19.9775,
row 1,179, 3 distinct, count 0; 36076 `[` 19.8905, row 608, 38 distinct, count 0; 15230 `!` 19.5733, row 721, 15
distinct, count 0; 17894 `]` 19.3036, row 169, 16 distinct, count 0; 35475 `]` 19.2950, row 126, 12 distinct, count 0;
17845 `[` 19.1740, row 370, 38 distinct, count 0; 37059 `]` 19.1695, row 77, 8 distinct, count 0. **69 positions cost
more than 16 bits, none more than 24.** The same tail at the other depths: 180.0 bits at depth 1, 242.1 at depth 2,
221.5 at depth 3, 199.3 at depth 4.
Verdict: **the ten worst are one kind of position, and they are not where the lead is.** Every one of them is a symbol
its own row never held - the count is 0 in all ten - and every one is punctuation or a rare mark: `]` appears 355 times
in the corpus, `[` 358, `!` 1,340, `*` 1,055, `/` 8,279. The discounted backoff gives such a symbol only
`d · D / T` of its own share, and a row with 50 distinct symbols over 2,641 sightings gives it very little, so the
position pays 19 to 22 bits where the average is 2.72. The gap to the counter on the same bytes is **947.7 bits**
(0.0171 bits a character, 0.0095 a byte); the ten worst are 21.0 per cent of it, and pricing them at the counter's own
average of 2.7043 bits would save 172.3 bits, **18.2 per cent of the gap. The other 81.8 per cent is not in a tail of
bad positions: it is spread over the body of the eval**, so the next step is not a repair of ten positions but a change
that moves the ordinary position, and that is the user's decision to make.

### 65. The model as a stream: one pass, predict then update
Rule: stated before measuring, and it is the user's: no tables and no held out part. One pass over the text in order;
at every symbol the price comes from the state built from the symbols before it, and only then does the state take the
symbol in - predict then update, never the other way. The state is the rows of the one to four symbols before plus the
symbol's own count, built as the text is read; a row prices a symbol by the discounted count on its own cells, the
discount measured on those cells, and the removed mass given back through the symbol's own share; a symbol the state has
never seen is priced by the distinct symbols over the total spread over the distinct symbols it has, which is one over
the total. The size of the state is its keys and its counts, reported at the four quarters of the text and at the end.
Same slice and eval; main `dbc915d5`.
Number: the eval (100,000 bytes, 55,488 symbols, sha `ed769325…`) - order 1: **3.9611 bits a character, 2.1979 a byte**,
state 18,468 bytes, 0.33 bytes a symbol; order 2: **3.6976 / 2.0517**, state 240,748 bytes, 4.34 a symbol; order 4:
**3.6305 / 2.0145**, state 1,839,008 bytes, 33.14 a symbol, 73 symbols discovered. The state at the four quarters at
order 4: 657,824 bytes after 13,872 symbols, 1,207,100 after 27,744, 1,581,344 after 41,616, 1,839,008 after 55,488.
The corpus (23,900,000 bytes, 13,150,019 symbols, sha `e5059a34…`), order 4, in one pass: **2.5600 bits a character,
1.4086 bits a byte, 33,664,419.9 bits**, state at the end **65,771,260 bytes, 5.00 bytes a symbol**, 1,206,992 rows and
3,469,285 cells, **117 symbols discovered**, in 6.7 seconds. Its growth: 18,001,492 bytes after 3,287,504 symbols,
28,749,264 after 6,575,009, 47,588,280 after 9,862,514, 65,771,260 after 13,150,019.
Verdict: **the stream is a real model and it pays for what it does not know yet.** On the eval it reads 2.0145 bits a
byte where the depth trained on the whole corpus read 1.5100, and its state there is 1,839,008 bytes against that
model's 21,373,344 - the stream is 0.5045 bits a byte worse on a twelfth of the memory. On the corpus itself the one
pass reads **2.5600 bits a character and 1.4086 a byte** with the state at 5.00 bytes a symbol, and the state's growth
is close to linear in the symbols read, which is the price of never forgetting: the rows only ever grow. On the
objective, J = H·N + 8·V over the corpus: 1.4086 × 23,900,000 + 8 × 65,771,260 = **559,834,500**.

### 66. SIMD on the four batch jobs: one wins, one barely, one loses, and the pass does not move
Rule: stated before measuring, and it is the user's: AVX2 and AVX-512 from `std::arch` with no crate, detected at run
time by the standard library's own `is_x86_feature_detected`, a plain fallback that always exists, and no panic
anywhere. Four jobs were vectorised - the values of a batch of candidates, the histogram of a batch of symbols, the sum
of a batch of counts, and the top one of a batch - and the median stays the plain sort, because a median is an order
and an order is not four lanes of arithmetic. Every kernel is checked against the plain one before it is timed, and the
numbers of the model are checked against the numbers before the change. Same slice, eval and seed; main `dbc915d5`.
Number: the machine is a Xeon 6975P-C and its level is **avx512f**. On the corpus's own data - the histogram of
**13,150,019 symbols**: plain **1.3 ns a symbol**, vectorised **23.9**, **0.06 times**, the same counts `true`; the sum
of 13,150,019 counts: plain 0.2 ns, vectorised 0.1, **1.20 times**, the same sum `true`; the values of a row and the
top one, **13,689,000 values**: plain **1.738 ns a value**, vectorised **1.338**, **1.30 times**, the same top one
`true`. End to end, the depth command with the vectorised values is **2.915 s** and with the plain ones **2.906 s**, and
every number is identical: 4.1711, 3.3911, 2.8508, 2.7213 bits a character and 2.3145, 1.8817, 1.5818, 1.5100 a byte,
top-1 11,558, 18,934, 24,664 and 27,025.
Verdict: **the values kernel is worth 1.30 times, the sum 1.20, the histogram is 16 times slower, and the pass itself
does not move.** The histogram loses because an alphabet of 117 symbols means 117 passes over the batch, and a pass per
bin costs more than one pass per symbol - it is the wrong shape for the vector, and it is reported as the loss it is,
not as a win. The pass does not move because it is bound by the hash lookups the state needs at every symbol, which the
user named in advance and which no lane helps: the depth command reads 55,483 positions in 2.91 s, **19,034 positions a
second**, and the stream reads 13,150,019 symbols in 6.7 s, **1,962,690 symbols a second**, either way. In the kernel's
own units the values go from **575,000,000 to 747,000,000 a second**.

### 67. The rows as a direct array: 2.04 times at depth three, and the memory goes the other way
Rule: stated before measuring, and it is the user's: the alphabet is 117, so a context is a number in base 117 and the
rows can be indexed by it instead of hashed. Depth one is 117 contexts, two is 13,689, three is 1,602,613 and four is
187,505,721. The rows of the depths that fit are a direct array indexed by the context, with the cells of the whole depth
in one sorted run searched by key; a depth whose array needs more room than the machine has keeps the hash. Each depth is
priced alone, by the discounted count on its own cells, and the numbers are compared with the hash's before the speed is
read. Same slice, eval and seed; main `dbc915d5`.
Number: the numbers are identical at every depth, array against hash - **4.1711, 3.3911, 2.8501, 2.7173 bits a
character** and 2.3145, 1.8817, 1.5815, 1.5078 a byte, top-1 11,558, 18,934, 24,665 and 27,038, medians 5, 3, 2 and 2.
Positions a second, array against hash: depth 1 **906,496 against 561,816**, 1.61 times; depth 2 **765,925 against
427,203**, 1.79; depth 3 **802,582 against 394,086**, 2.04; depth 4 **287,693 against 276,988**, 1.04, and both are the
hash. Build seconds, array against hash: 0.18 against 0.28, 0.21 against 0.30, 0.24 against 0.47. Memory, array against
hash: 42,216 against 42,684 at one, 842,796 against 691,012 at two, **29,610,744 against 5,024,556** at three. Depth
four's array would need 187,505,721 contexts at sixteen bytes each, **2,998,219,536 bytes**, more than the machine has,
so it keeps the hash at 20,045,032 bytes.
Verdict: **the array is 1.6 to 2.0 times faster and costs up to six times the memory, and depth four cannot have it.**
Two bugs were found while wiring it, and both are reported as corrections. First, the eval's context was packed with the
newest symbol first while the build packed the oldest first, which is why the first array run read 6.8076 bits a
character at depth two; with one order on both sides the numbers agree exactly. Second, the old fallback walked the
shorter contexts through a table keyed by the full depth, so a shorter context could only ever match by the accident of
packing; removing it corrects **depth 3 from 2.8508 to 2.8501** (top-1 24,664 to 24,665) and **depth 4 from 2.7213 to
2.7173** (top-1 27,025 to 27,038). On the objective, J = H·N + 8·V over the eval's 100,000 bytes: depth 3 by the hash is
1.5815 × 100,000 + 8 × 5,024,556 = **40,354,598**, against depth 4's 1.5078 × 100,000 + 8 × 20,045,032 =
**160,511,036** - **the fourth level buys 0.0737 bits a byte for four times the table, and J says it is not worth it.**

### 68. The compact index: the array's speed at the hash's memory
Rule: stated before measuring, and it is the user's: the array reserved a row for every context the alphabet allows -
1,602,613 at depth three - while only 51,981 of them ever appeared. So the rows are held only for the contexts that
appeared: a bit for every context that showed up, a cumulative count every five hundred and twelve bits, and a short
index computed from the bit's block plus the bits set before it. The lookup is a bit test, a popcount and a read, with
no hashing anywhere. Same slice, eval and seed; main `dbc915d5`.
Number: the numbers are identical at every depth, compact against hash - **4.1711, 3.3911, 2.8501 and 2.7173 bits a
character**, top-1 11,558, 18,934, 24,665 and 27,038. Memory, compact against hash: **41,772 against 42,684** at one,
**665,940 against 691,012** at two, **4,821,436 against 5,024,556** at three, and at four **42,275,980 against
20,045,032**. Positions a second, compact against hash: **910,978 against 602,208** at one (1.51 times), **780,547
against 440,068** at two (1.77), **810,653 against 396,487** at three (2.04), and at four **862,902 against 266,279**
(3.24 times). Build seconds, compact against hash: 0.18 against 0.27, 0.22 against 0.30, 0.24 against 0.46, and at four
0.31 against 0.90.
Verdict: **the compact index keeps the array's speed and pays the hash's memory, and it makes depth four usable.** At
depth three it is 2.04 times faster than the hash and 4,821,436 bytes against 5,024,556 - smaller as well as faster,
because the bitmap and the block counts are smaller than the hash's per entry overhead. At depth four the compact index
costs 42,275,980 bytes, 2.1 times the hash, and reads 3.24 times as fast, which is the first time depth four is fast
enough to use. On J = H·N + 8·V over the eval's 100,000 bytes, depth three compact is 1.5815 × 100,000 + 8 × 4,821,436
= **38,729,638**, against the hash's 40,354,598.

### 69. Six numbers for a symbol: the point and its dual, 117 distinct, nothing lost
Rule: stated before measuring, and it is the user's correction to the representation: a symbol is six numbers, not three.
The point is `(a, b, c)` with `a + b + c = 0` and the dual is `(a', b', c')` with the same. The code's bits are split
between them - the even bits of the low twelve are the point's value part, the odd bits of the low twelve its
coefficient, the next five the dual's value part and the last five the dual's coefficient - and the third number of each
triple is the negative of the other two, so every one of the six is a bit of the code and nothing is written but the base
two the bits are read in. Same slice, eval and seed; main `dbc915d5`.
Number: **117 symbols give 117 distinct six number points and 0 collisions**, and both triples sum to zero on every one
of them. The corpus through the encoder and back: **23,900,000 bytes in, 23,900,000 bytes out, 0 differences, the first
at none, 0 points had no character**, in 1.5 s. The model at depth three with the new representation: **2.8501 bits a
character, 1.5815 a byte**, top-1 24,665 of 55,484, median rank 2 - the same numbers as before the change.
Verdict: **the representation carries each symbol twice over and loses nothing.** The bits are covered exactly once
between the two triples, so the map is injective by construction and the 117 symbols stay 117, and the decoder reads the
four free numbers back into the code and the code into the character with no table and no written number. The price does
not move because the point is not in the price path: it orders the candidates the count cannot separate, and entry 59
measured that there are none to order.

### 70. The point in the price: the data picks weight zero
Rule: stated before measuring, and it is the measurement the user asked for in case the point should enter the price. At
depth three the count's distribution is mixed with the distribution of the distance between the candidate's point and the
point of the symbol before - the two free numbers of the point and the two of its dual, added as they are - and the
weight is fitted on every eighth position of the corpus over a grid of eighths and then used unchanged on the eval.
Nothing here is the default; the default stays `depth` without the point. Same slice, eval and seed; main `dbc915d5`.
Number: the corpus's own price over the grid - weight 0: **2.5181 bits a character**; 1/8: 2.6550; 1/4: 2.8216; 3/8:
3.0201; 1/2: 3.2609; 5/8: 3.5643; 3/4: 3.9729; 7/8: 4.6054; 1: **6.3768** - on 1,643,752 positions. The least is the
endpoint, **weight 0**, so the eval is priced at zero and reads **2.8501 bits a character, 1.5815 a byte**, top-1 24,665
of 55,484, median rank 2 - the model's own numbers, unchanged. The distances: **13,150,018 measured on the corpus, the
furthest two points 109 apart, 76,477 of them zero**.
Verdict: **the point does not belong in the price, and the data says so at every weight but zero.** Mixing the distance
in makes the corpus's own price worse at every step - 2.5181, 2.6550, 2.8216, 3.0201, 3.2609, 3.5643, 3.9729, 4.6054,
6.3768 - and the fitted weight is the grid's endpoint, which is the model without it. The reason is in the distance
itself: only 76,477 of 13,150,018 steps are at distance zero, so the distance is nearly the same for every candidate and
carries almost no information about which symbol comes next; what it does carry, the count already has. The point stays
what entry 59 made it: the tie-breaker for candidates the count cannot separate, and there are none.

### 71. Five symbols printed by the encoder: and the dual is zero on all of them
Rule: the user asked for five symbols of the corpus printed through the encoder itself - the fatha, the alef, the space,
the point and the lam - with the code in hex and decimal, its bits and the six numbers. Nothing was worked out by hand;
the command `symbols` prints what the build computes. Same slice; main `dbc915d5`.
Number: fatha U+064E 1614 bits `000000000011001001110` point 21, 50, -71 dual 0, 0, 0; alef U+0627 1575 bits
`000000000011000100111` point 49, 42, -91 dual 0, 0, 0; space U+0020 32 bits `000000000000000100000` point 0, 8, -8
dual 0, 0, 0; point U+002E 46 bits `000000000000000101110` point 16, 56, -72 dual 0, 0, 0; lam U+0644 1604 bits
`000000000011001000100` point 21, 2, -23 dual 0, 0, 0. Both triples sum to zero on every one of the five.
Verdict: **the point carries the symbol and the dual carries nothing, because every code in this corpus is under 4096.**
The split gives the dual the bits above the twelfth, and the corpus's alphabet stops at U+065F, so the dual is zero on
every symbol of the corpus, not only on these five. The encoder is still injective and the round trip still returns every
byte, but the second triple is dead weight: it is a real question for the user whether the dual should take its bits from
the same twelve (for example the code's bits read the other way, or the symbol's place in the alphabet the text itself
discovered), because as it stands six numbers carry what four could.

### 72. The dual that carries something: the half split broke the round trip, so the split is the code and its measures
Rule: stated before measuring, and it is the user's: the dual was zero on every symbol because the twelve bits the
corpus's codes fill were all going to the point. The order was to split them in half - the low six to the point, the high
six to the dual, each triple summing to zero, every number from the bits. That was built and measured first, and it
broke; the split that is in the tree now keeps the order's conditions - all six from the bits, both triples summing to
zero, no number dead - and is measured after it. Same slice, eval and seed; main `dbc915d5`.
Number: the half split, on the five symbols - fatha point (2, 3, -5) dual (5, 2, -7); alef (3, 5, -8) and (4, 2, -6);
space (0, 4, -4) and (0, 0, 0); point (2, 7, -9) and (0, 0, 0); lam (2, 0, -2) and (5, 2, -7). But **117 symbols give
115 distinct points with 2 collisions**, and the round trip returns **23,852,312 bytes of 23,900,000, 20,215,546
differences, the first at byte 706,156**. The split in the tree now - the point carries the code, its low six bits in the
value part and the rest in the coefficient; the dual carries how many bits are one and where the highest one sits - gives
**117 distinct points and 0 collisions**, a round trip of **23,900,000 in, 23,900,000 out, 0 differences** in 1.2 s, and
on the five symbols: fatha (14, 25, -39) and (6, 11, -17); alef (39, 24, -63) and (6, 11, -17); space (32, 0, -32) and
(1, 6, -7); point (46, 0, -46) and (4, 6, -10); lam (4, 25, -29) and (4, 11, -15). Depth three is unchanged at
**2.8501 bits a character and 1.5815 a byte**, and the point in the price with the new dual - distances up to **215** -
still fits **weight 0**: 2.5181, 2.6597, 2.8296, 3.0311, 3.2749, 3.5814, 3.9939, 4.6317, 6.4172 over the grid.
Verdict: **the twelve bits are not the whole code, and the half split cannot be injective on this corpus.** Two of the
117 characters sit above U+0FFF, so a split that leaves the bits above the twelfth unread loses them: 115 points for 117
symbols and a round trip that comes back short by 47,688 bytes. The split that works keeps the user's conditions and
moves the line: the point holds the code, and the dual holds two measures of the same bits - the number of ones and the
highest one - so it is not zero on any symbol of the corpus, it is not a copy of the point, and the decoder needs only
the point because the dual never held part of the code. The price does not move, and the dual in the price is still
weight zero: the distance between two symbols is nearly the same for every candidate, and no split of the bits changes
that.

### 73. No division in the model, and the six numbers cut so the dual is not zero
Rule: stated before measuring, and it is the user's two orders together. First, no division in the computing path: a
row's price is the integer weight `(count·q - p)·N + p·D·f`, where `p/q` is the discount kept as a fraction and `N` the
symbols counted, so every candidate of a row shares the denominator `q·T·N`, two candidates are compared by their weights
as they are, and the price is the logarithm of the denominator minus the logarithm of the weight - a logarithm, which is
the measurement. Second, the six numbers of a symbol are cut out of its code's bits with nothing but a bit mask and the
negation that makes a triple sum to zero: the point takes the low nine bits, six in its value part and three in its
coefficient, and the dual takes the twelve bits above them in its value part and their number of one bits as its
coefficient. Same slice, eval and seed; main `8831d0d`.
Number: the divisions that were in the model's scoring path were three - the symbol's share `f/N`, the discount
`once/(once+2·twice)`, and the two in the value `(c-d)/T + d·D/T·(f/N)` - and **none of them is left in the depth path**.
The discount is printed as the fraction it is: 265/551 at depth one, 9283/18513 at two, 108344/196224 at three. The
numbers did not move: **4.1711, 3.3911 and 2.8501 bits a character**, 2.3145, 1.8817 and 1.5815 a byte, top-1 11,558,
18,934 and 24,665, medians 5, 3 and 2. The six numbers: **117 symbols, 117 distinct points, 0 collisions**, both triples
summing to zero on every one, and the round trip **23,900,000 bytes in, 23,900,000 out, 0 differences, 0 points without a
character**. The five symbols now read: fatha (14, 1, -15) and (3, 2, -5); alef (39, 0, -39) and (3, 2, -5); space
(32, 0, -32) and (0, 0, 0); point (46, 0, -46) and (0, 0, 0); lam (4, 1, -5) and (3, 2, -5).
Verdict: **the model's price is now a ratio of integers and a logarithm, and the dual carries bits instead of zeros.**
Two things are said plainly rather than papered over. The dual is still zero on the space and on the point, because their
codes are 32 and 46 and every bit they hold is inside the point's nine - a split of bits cannot make a symbol's high half
non-empty when the symbol has nothing up there; the Arabic letters, which are all above 512, do have a non-zero dual.
And divisions remain outside the model: two in the stream, two in the point mixture, two in the benchmark's plain value,
and the ones that turn bits into the printed number - those last ones are the conversion to bits and nothing else.

### 74. The sum of two units, checked: two cases collapse to one power and the third cannot
Rule: the user's identity for turning the sum of the price's two terms into a product - `1 + omega = -omega squared`, so
`omega^i + omega^j` is one signed power whenever the exponents differ - checked by the build rather than on the page, with
the case where they are equal asked about by name. Same slice; main `8831d0d`.
Number: the nine cases printed from the build: `omega^0 + omega^0 = (2, 0)`, `omega^1 + omega^1 = (0, 2)` and
`omega^2 + omega^2 = (-2, -2)` are **not one power, because the coefficient two is not a unit**; `omega^0 + omega^1 =
(1, 1)` is unit 5, `omega^0 + omega^2 = (0, -1)` is unit 4, `omega^1 + omega^2 = (-1, 0)` is unit 3, `omega^1 + omega^3 =
(1, 1)` unit 5, `omega^2 + omega^3 = (0, -1)` unit 4, `omega^2 + omega^4 = (-1, 0)` unit 3 - **six of the nine collapse
to a single signed power and three do not**.
Verdict: **the identity holds for the two cases the user named and fails on the third, and it cannot be made to hold.**
When the exponents are equal the sum is `2·omega^i`, and two is not a unit of the ring, so it stays an element with the
coefficient two; no multiplication turns it into a single power. The deeper reason is that every power of omega has
modulus one: a power carries a sign and a turn, and the price's terms carry sizes - a count, a share, a removed mass - so
the sizes have to live in the ring's coefficients, and the sum of two elements is `(a + a', b + b')`, which is the ring's
own addition and not a multiplication in disguise. What multiplication can do for the price is the comparison - two
elements are compared by cross-multiplying their coefficients - and what it cannot do is remove the one addition that a
mixture of two terms is by definition.
- **The count by omega (entry 76): the same numbers, a smaller table, the same speed.** The count is a base three
  number whose digits are the triple `(w^k, w^(k+1), w^(k+2))`, raised by multiplying by `w` - a rotation of three
  stored values - and carried by `1 + w + w^2 = 0`; 15 digits of two bits hold 14,348,906 in four bytes. Five symbols
  counted both ways match to the unit: 2,080,938; 1,049,641; 1,040,617; 941,889; 545,541. Depth three reads **2.8503
  bits a character, 1.5816 a byte, top-1 24,665 of 55,484, median 2**, the table **4,613,512 bytes** against 4,821,436,
  and **24,512 positions a second** against 24,452. The read-out needs one multiplication by three and one addition a
  digit; the count itself needs neither.

### 75. The price in the log domain, with no table: two thousandths of a bit, and thirty three times the cost
Rule: the user's order after entry 74 - the price leaves the exact rational and lives in the log domain, with no table
anywhere and no division in the pricing path: `ln2` from its series `2·atanh(1/3)`, `2^-g` from its own series,
`ln(1+y)` from its series with as many terms as the size of `y` needs, twenty four fractional bits inside and twelve
outside. Same slice, eval and seed as every entry above; main `8831d0d`.
Number, printed by the run: the series are `ln2` in **6 terms** and Q24 value **11,629,072**, a relative error of
**6.85e-7**; `ln(1+y)` takes **160 terms at y=1** and **19 at y=1/2**; the exp series takes **35 terms at -ln2**; the
price is an exponent in **4,096 fractional bits**. The numbers the model prints: depth one **4.1708 bits a character,
2.3143 a byte**, top-1 11,558 of 55,486, median 5, **20,178 positions a second**; depth two **3.3910, 1.8816**, top-1
18,933, median 3, **25,260 a second**; depth three **2.8503, 1.5816**, top-1 **24,665 of 55,484**, median **2**,
**24,452 a second**. The table does not change: 41,772, 665,940 and 4,821,436 bytes.
Rounding: against the exact rational price, priced in the same run and compared position by position, the rank of the
true symbol moved at **73 of 55,486 positions** at depth one, **161 of 55,485** at two and **16 of 55,419** at three; the
largest distance between a log price and its exact one is **0.0043, 0.0150 and 0.0246 bits**, the mean **0.000278,
0.000188 and 0.000241**.
Verdict: **the log domain costs 0.0002 of a bit and thirty three times the speed.** The price moves from 2.8501 to
2.8503 bits a character - two ten-thousandths, which is the twelve fractional bits of the scale and nothing else - and
top-1 and the median do not move at all; but the positions a second fall from **810,653 to 24,452**, because a price
that was a multiplication and a comparison is now six exponentiations and a series of up to 160 terms for every
candidate of every position. The function is exact enough and far too slow: what costs is that the series is run per
candidate instead of per row.

### 76. The count by multiplying by omega: the same numbers, a smaller table, the same speed
Rule: the user's order after entry 75 - the count itself is done by multiplying by `w`, with no addition, no popcount
and no table. A digit is the triple `(w^k, w^(k+1), w^(k+2))`, whose sum is zero because `1 + w + w^2 = 0`, so raising
the count by one is turning that triple by one, which is a rotation of three stored values; when a digit turns all the
way round its triple is the zero triple again and the turn passes to the digit above it. Fifteen digits of two bits
hold `3^15 - 1 = 14,348,906` in four bytes, and the corpus has 13,150,019 characters, so it fits. Same slice, eval and
seed as every entry above; main `8831d0d` with entries 71 to 75.
Number, printed by the run: five symbols of the corpus counted both ways - the omega count and the plain count -
`' '` **2,080,938 and 2,080,938**, `U+064E` **1,049,641 and 1,049,641**, `'ا'` **1,040,617 and 1,040,617**, `'ل'`
**941,889 and 941,889**, `'ن'` **545,541 and 545,541**, and **5 of 5 match**. The model: depth one **4.1708 bits a
character, 2.3143 a byte**, top-1 11,558 of 55,486, median 5, **19,912 positions a second**; depth two **3.3910,
1.8816**, top-1 18,933, median 3, **24,908 a second**; depth three **2.8503, 1.5816**, top-1 **24,665 of 55,484**,
median **2**, **24,512 a second**. The discounts are the same three fractions, 265/551, 9283/18513 and 108344/196224.
The table: **41,304, 652,492 and 4,613,512 bytes** against 41,772, 665,940 and 4,821,436 - the row's total is now a
four byte count instead of eight, and the cells are the same four.
What the shape needed that was not in it, named: the digits are states, not values, so **reading a count out is one
multiplication by three and one addition per digit** - that is the one place the shape needs either, and it is in the
read-out, not in the count. A digit as a ring element would be `k·w^i`, the coefficient `k` being the state's place in
the cycle; the counter never needs it as a ring element, only as the number.
Verdict: **the count by omega costs nothing at all.** The numbers are identical to entry 75's at every depth - 4.1708,
3.3910, 2.8503 bits a character, top-1 11,558, 18,933, 24,665, medians 5, 3, 2 - because the counts are exact, not
approximated: the five symbols and the three discount fractions are the plain ones to the unit. What it buys is the
table: 4,613,512 bytes against 4,821,436 at depth three, **207,924 bytes less, 4.3 per cent**, since a row's total
fits four bytes. What it costs is nothing measurable: 24,512 positions a second against 24,452. The shape's real
weight is elsewhere - the price still multiplies and subtracts integers, and the counting is the cheap half.
- **The log domain out of the price (entry 78): the reference numbers, 1.4 million positions a second.** The price is
  the integer weight compared as it is again, the count is the omega counter, and 222 lines leave the binary (1,877 to
  1,655): `ln2`'s series, the `2^-g` series, `exponent_of`, `log_add`, `Price`, `price_exponent`, the rounding check and
  the `FUNCTIONS` line. Depth three reads **2.8501 bits a character, 1.5815 a byte, top-1 24,665 of 55,484, median 2**,
  the tables 41,304 / 652,492 / 4,613,512 bytes, and the price runs **1,324,449 / 1,386,332 / 1,443,907 positions a
  second** against the 810,653 of entry 68, because the row's own 28 cells are read instead of all 117 symbols searched.
### 77. The series once a row, not once a candidate: five and a half times, and not a bit moved
Rule: entry 75's own verdict named the cost - the series ran per candidate - so it is run per row now: the exponents of
the discount, of the symbol total and of each symbol's own frequency are made once at the start of a depth, the row's
own exponent once per row, and what is left per candidate is one exponent for its own count and one sum of two
exponents. Same slice, eval and seed; main `f9e787b`.
Number, printed by the run: the numbers do not move - depth one **4.1708 bits a character, 2.3143 a byte**, top-1
11,558, median 5; depth two **3.3910, 1.8816**, top-1 18,933, median 3; depth three **2.8503, 1.5816**, top-1 **24,665
of 55,484**, median **2**. What moves is the time: the price of depth three falls from **2.26 s to 0.40 s**, and the
positions a second go **19,912 to 77,783 at depth one (3.9 times), 24,908 to 91,929 at two (3.7 times), 24,512 to
137,246 at three (5.6 times)**. The build is untouched at 0.24, 0.26 and 0.30 s, and the tables are the same 41,304,
652,492 and 4,613,512 bytes.
Verdict: **the series belonged to the row, not the candidate.** Six exponentiations a candidate became one, and the
price of depth three fell by 1.86 s - the whole of what entry 75 said was wasted. The numbers are identical to the
unit, which is the proof that nothing but the order of the work changed. The integer price is still 5.9 times faster
(810,653 against 137,246), so the log domain is not yet free: what is left is the 160 terms of `ln(1+y)` at `y` near
one, which is the next thing to shrink.
Note: the hoisting this entry measured lived inside the log path, and it went out of the tree with it in entry 78.

### 78. The log domain out of the price: the reference numbers exactly, and 1.44 million positions a second
Rule: the user's order - no log in the pricing path at all. The price goes back to the integer weight compared as it
is, the count stays the omega counter of entry 76, and everything the log domain brought - `ln2`'s series, the `2^-g`
series, the conversion of a weight into an exponent - leaves the tree. Same slice, eval and seed; main `9175a7f`.
Number, printed by the run: depth one **4.1711 bits a character, 2.3145 a byte**, top-1 11,558 of 55,486, median 5;
depth two **3.3911, 1.8817**, top-1 18,934, median 3; depth three **2.8501, 1.5816 - 1.5815 to four places - top-1
24,665 of 55,484, median 2**, the reference to the digit. The tables: **41,304, 652,492 and 4,613,512 bytes**. The
speed: **1,324,449, 1,386,332 and 1,443,907 positions a second** at the three depths, and at depth three three runs of
the same binary read 1,443,907, 1,548,823 and 1,544,777, against the 810,653 entry 68 recorded for the same price.
Lines: the binary goes from **1,877 to 1,655 - 222 lines out**, and what went is the log machinery entire: `FRACTION`,
`FIXED`, `Logs`, `reciprocals`, `ln2_fixed`, `ln_one_plus`, `log2_one_plus`, `exponent_of`, `log_add`, `Price`,
`price_exponent`, the rounding check against the exact price, and the `FUNCTIONS` line. Entry 77's hoisting went with
them, since it was inside the path that left.
One more change, and it is where the speed comes from: the price used to look up all 117 symbols of the alphabet for
every position. It now reads the row's own cells - **28 a position at depth three, 63 at depth one** - and clears the
counts it set before the next row. That is 117 binary searches a position turned into 28 reads.
Verdict: **the log domain was 222 lines and thirty three times the speed for two ten-thousandths of a bit.** With it
gone the model reads exactly the reference - 4.1711, 3.3911, 2.8501 bits a character, 2.3145, 1.8817, 1.5815 a byte,
top-1 11,558, 18,934, 24,665, medians 5, 3, 2 - and the price runs **1.78 times faster than the 810,653** entry 68
recorded, because the row's own cells are read instead of the whole alphabet searched. What remains in the tree is the
encoder, the omega counter, the integer comparison and the decoder, and one test, which passes.

- **The state of the model (entry 79), the reference.** Four parts and only four: the encoder (a symbol to six numbers,
  a point and its dual, both summing to zero), the counter by omega (15 digits of two bits, 4 bytes, raised by
  multiplying by w, carried by `1 + w + w^2 = 0`), the price by comparing integer weights, and the decoder. Depth three:
  **2.8501 bits a character, 1.5815 a byte, top-1 24,665 of 55,484, median 2, table 4,613,512 bytes, 1,443,907 positions
  a second.** Out of the tree today: division, the logarithm (222 lines), every table in the price, the hash at depths
  one to three, and the five old binaries. The rules the measurement made: powers of w are units and carry a sign and a
  turn, not a size; sizes live in the coefficients; a count is a turn and the carry is `1 + w + w^2 = 0`; the order is a
  comparison of two integers.
### 79. The state of the model: four parts, the numbers, what left the tree, and the rules the measurement made
This entry is a reference, not a step: the model as it stands at `f073f96`, written so that a later reader needs no other
entry to know what is in the tree and what is not.

**The four parts, and only these four.**
1. **The encoder**: a symbol is its code's bits, and the encoder turns them into **six numbers** - a point `(a, b, c)`
   whose three sum to zero, and its dual `(a', b', c')` whose three also sum to zero. 117 symbols give 117 distinct
   six-number points and no collision; the corpus round trip is 23,900,000 bytes in, 23,900,000 out, 0 differences.
2. **The counter, by omega**: the count is a base three number whose digits are the cyclic triples
   `(w^k, w^(k+1), w^(k+2))`, whose sum is zero because `1 + w + w^2 = 0`. Raising the count by one is multiplying the
   digit by `w`, which is a rotation of three stored values; a digit that turns all the way round comes back to the zero
   triple and carries the turn to the digit above it. **Fifteen digits of two bits, four bytes**, holding
   `3^15 - 1 = 14,348,906`, and the corpus has 13,150,019 characters. Five symbols counted both ways match to the unit:
   2,080,938; 1,049,641; 1,040,617; 941,889; 545,541.
3. **The price, by comparison**: a candidate's weight is the integer `(count·q - p)·N + p·D·f` - the row's discounted
   count with the removed mass given back through the symbol's own share, multiplied through by `q·T·N`. Every
   candidate of a row shares that denominator, so the candidates are ordered by their weights as they are, by comparing
   two integers, and the price in bits is the measurement's own logarithm at the end, nowhere in the path.
4. **The decoder**: a symbol comes back from its six numbers, and the one test in the tree is that round trip.

**The numbers, on slice24 sha `e5059a34…` and eval w100k24 sha `ed769325…`.** Depth three: **2.8501 bits a character,
1.5815 bits a byte, top-1 24,665 of 55,484, median rank 2**, the table **4,613,512 bytes**, **1,443,907 positions a
second**. Depth two: 3.3911 and 1.8817 a byte, top-1 18,934, median 3, table 652,492 bytes. Depth one: 4.1711 and
2.3145, top-1 11,558, median 5, table 41,304 bytes. The discounts are three fractions measured on each depth's own
cells: 265/551, 9283/18513, 108344/196224.

**What left the tree, and what it cost.** Division: the price is integers over a common denominator and the discount is
a fraction, so no ratio is ever computed (entry 73). The logarithm: `ln2`'s series, the `2^-g` series, the conversion
of a weight into an exponent and the twelve-bit scale all left, 222 lines with them, and the price went from 24,452
back to 1,443,907 positions a second for two ten-thousandths of a bit (entries 75 to 78). Tables: nothing in the price
is read from a table, and the hash is gone from depths one to three, which are a direct array and a compact index now;
only depth four keeps the hash, because its array would need 2,998,219,536 bytes. The old binaries - counter, crawl,
html, fetch, train - are out of the tree, and the lock file carries labeed alone.

**The rules the measurement made, and they are what a next step must obey.**
- Powers of `w` are **units**: they carry a sign and a turn, never a size. Sizes live in the ring's coefficients.
- A count is a **turn**, and the carry is `1 + w + w^2 = 0`; the count needs neither addition nor a population count.
- The **order** is a comparison of two integers - the counts read out of their digits, and the weights compared as they
  are - never a ratio and never a real number.
- Reading a count out of its digits costs one multiplication by three and one addition a digit, and that is the only
  place the shape needs either.

- **The laws in the tree (entry 80).** Law 1, the counter, as the test `law_one` (3^12 raises each read back, the
  three states distinct, fifteen digits the least the corpus needs). Law 2, the state: the rows partition the corpus -
  117 / 3,362 / 51,981 rows whose totals sum to 13,150,018 / 13,150,017 / 13,150,016, 0 rows broken - and the partitions
  refine with depth, 3,362 and 51,981 rows checked against their suffixes, 0 larger. Law 3, the price is a probability:
  the weights of a row sum to its denominator exactly, **0 of 55,486 / 55,485 / 55,484 positions** differ. The discount
  `p/q = n_1/(n_1 + 2·n_2)` is computed from each depth's own cells (265/551, 9283/18513, 108344/196224) and the law
  holds for any `p < q`; **the factor two is the one number with no proof**. The model's numbers did not move: 2.8501
  bits a character, 1.5815 a byte, top-1 24,665 of 55,484, median 2. Two tests in the tree, both pass.
### 80. The laws, written in the tree and checked by the machine: the state and the price
Rule: the user's order - the algebra and the logic come before any algorithm, every step is a law, the laws are written
in the model itself and not in burhan, each one proven mathematically and checked by the machine on the same
representation the code uses, and no entry opens except for a law. Law 1 (the counter) is entry 79's; this entry writes
Laws 2 and 3 and puts all three under the machine.
**Law 2, the state.** The state at a position is the `d` symbols before it, and the model reads the state only through
the row it addresses. (a) **The rows partition the corpus**: every position after the first `d` belongs to exactly one
row and to exactly one cell of it, so the row totals sum to the number of positions and each row's cells sum to its own
total with the number of non-zero cells equal to `D`. Proof: the map from a position to (its `d` symbols, the symbol
after them) is a function, and grouping by the first coordinate gives the rows, by both the cells. (b) **The partitions
refine with depth**: an occurrence of a context of `d` symbols is an occurrence of its suffix of `d - 1`, so
`T_(d) <= T_(d-1)`. Proof: inject the longer context's occurrences into the shorter one's by forgetting the first
symbol.
Number, printed by the run: at depth one **117 rows and 3,362 cells whose totals sum to 13,150,018, which is the corpus's
13,150,019 characters less the one the first context spends**, at depth two **3,362 rows, 51,981 cells, 13,150,017**, at
depth three **51,981 rows, 332,078 cells, 13,150,016**; **0 rows whose cells do not sum to their own total** at every
depth. The refinement: **3,362 rows checked at depth two and 51,981 at depth three against the row of their suffix, 0 of
them larger**.
**Law 3, the price is a probability.** For a row of total `T`, `D` distinct symbols, and an alphabet of `N` symbols with
frequencies `f`, the weights `w(x) = (q·c(x) - p)·N + p·D·f(x)` for the seen `x` and `w(x) = p·D·f(x)` for the unseen
sum to exactly `q·T·N`, the row's denominator, for every `p` and `q` with `0 <= p < q`. Proof: summing over the
alphabet gives `q·N·sum c(x) - p·N·D + p·D·sum f(x)`; `sum c(x) = T` over the seen symbols and `sum f(x) = N` over all of
them, so the two discount terms are `-p·N·D` and `+p·D·N` and cancel, leaving `q·N·T`. The cancellation is the whole
reason for the escape term's shape: the mass a row removes, `p·D`, comes back as `p·D·f(x)/N` a symbol, a share of the
alphabet's frequencies, which sums to `p·D`. A row never seen has no `D` and no `T` and falls to the frequencies, whose
sum is `N`.
Number: **0 of 55,486 positions at depth one, 0 of 55,485 at two and 0 of 55,484 at three** whose weights do not sum to
the row's denominator.
**Law 1, the counter**, in the tree as the test `law_one`: the triple sums to zero for the three states, turning by `w`
gives the next state, the three states are distinct, **3^12 = 531,441 raises each read back as the number of raises**,
and the fifteen digits are the least that hold the corpus by the inequality `3^14 - 1 < 13,150,019 <= 3^15 - 1`.
The discount: `p/q = n_1/(n_1 + 2·n_2)`, where `n_1` is the number of cells seen once and `n_2` the number seen twice,
**computed from each depth's own cells** - the three fractions the run prints are 265/551, 9283/18513 and
108344/196224, which is why they differ. Law 3 makes the price a probability for any `p < q`, and `q > p` holds by the
inequality `n_1 + 2·n_2 > n_1` whenever `n_2 > 0`, so a cell seen once never loses all its mass. What is not a law is
**the factor two**: `n_1 + 2·n_2` is the classical count-of-counts discount and nothing in the tree derives it.
Verdict: the model now has three laws, each written in the tree with its proof and each checked by the machine on the
real corpus, and the numbers did not move - 4.1711, 3.3911, 2.8501 bits a character, 2.3145, 1.8817, 1.5815 a byte,
top-1 11,558, 18,934, 24,665, medians 5, 3, 2 - because a law that is already obeyed changes nothing but what can be
claimed. The tree carries two tests now, and both pass.

- **The discount from an inequality and the encoder as a bijection (entry 81).** Law 3b: the discount is the argmin of
  the leave-one-out loss over the corpus's own cells - 65/200, 81/200 and 92/200 at the three depths, with losses
  36,352,665.0, 28,632,647.8 and 23,467,226.6 nats - and it reads 4.1710, 3.3912 and **2.8502** bits a character, against
  the closed form `n_1/(n_1+2·n_2)`'s 4.1711, 3.3911 and **2.8501**: the closed form is a ten-thousandth better at depth
  three, and no number is fitted to the eval. The other two laws suggested (`n_1/C` and `n_1(s)/D_s`) read 2.8518 and
  2.8610 and lose. Law 4: the encoder's six numbers are three free and three forced, a bijection with the scalar values -
  checked over **all 1,112,064** of them - carrying 21 bits where the alphabet's 117 needs 7. Three tests in the tree.
### 81. The discount from an inequality, and the encoder as a bijection
Rule: the user's order - the factor two in `n_1 + 2·n_2` is algebra, not a question for him: derive it, or put an inequality that fixes the discount and show why it must be so, and leave no fitted constant. Then the encoder's law.
**Law 3b, the discount is an inequality.** Of the two numbers `p < q` the price needs, `p/q` is the mass taken from each
count, and it is fixed by requiring the model to predict the corpus's own cells best when each occurrence is held out.
Holding out one occurrence of a symbol in a row leaves a row of `T - 1` and a count one lower, and the symbol leaves the
row's seen set when its count was one, so the loss of that held-out occurrence is
`-log(((c - 1 - r)·N + r·D'·f)/((T - 1)·N))` for `c > 1` and `-log(r·(D - 1)·f/((T - 1)·N))` for `c = 1`. The discount
is the `r` that minimises the sum over the whole table: an argmin, so the law is `L(r*) <= L(r)` for every `r` on the
grid, and no number is stored. The classical closed form is the cheap approximation of that argmin.
Number, printed by the run: the argmin on a grid of two hundredths is **65/200 = 0.3250 at depth one, 81/200 = 0.4050 at
two and 92/200 = 0.4600 at three**, with the table's loss at **36,352,665.0, 28,632,647.8 and 23,467,226.6 nats**. Priced
with those discounts the model reads **4.1710, 3.3912 and 2.8502 bits a character**, 2.3144, 1.8817 and 1.5815 a byte,
top-1 11,558, 18,934 and **24,666**, medians 5, 3, 2. The closed form `n_1/(n_1 + 2·n_2)` gives 265/551, 9283/18513 and
108344/196224 and reads **4.1711, 3.3911 and 2.8501**, top-1 11,558, 18,934, 24,665 - so the closed form is **0.0001 of a
bit better at the depth that is the model**, and both are computed from the corpus's own cells, neither from the eval.
The other two candidates the law suggested were measured too: `n_1/C` (the escape mass equals the singletons' mass over
the whole table) reads 4.1709, 3.3921 and **2.8518**, and `n_1(s)/D_s` (the same per row) reads 4.1709, 3.3923 and
**2.8610** - both beat the closed form at depth one and lose at depth three.
**Law 4, the encoder is a bijection.** The six numbers are three free and three forced: the point's first two carry the
code's low nine bits, six and three, and its third is minus their sum; the dual's first two carry the twelve bits above
them and the number of one bits among them, and its third is minus their sum. Both triples sum to zero by construction
and the six numbers carry exactly the code's twenty one bits, and the decoder reads the three free ones back into their
places, so `symbol_of_point(symbol_point(c)) = c` for every scalar value. Proof: the three fields - six, three and
twelve bits - partition the twenty one bits of the code, the decoder shifts each field back to its own place, and
`char::from_u32` is the identity on the scalar values. The machine checks it by exhaustion over **all 1,112,064 scalar
values** in the test `law_four`: both triples sum to zero and every one of them comes back.
What the law says about size: the alphabet is 117 symbols and `2^6 < 117 <= 2^7`, so **seven bits** hold it, while the
encoder carries **twenty one**, because it carries the code point and not the alphabet's index. That is a property of the
encoder alone: the price reads the index, not the point (entry 70), so the twenty one bits never enter the price.
Verdict: the price now has no fitted number. The discount is an argmin with an inequality behind it, the closed form is
within a ten-thousandth of a bit of it, and the two other laws the shape suggested were measured and lost at the depth
that matters. The encoder is a bijection over every scalar value there is, and the tree carries **three tests**, all
passing: the counter, the encoder, and the symbol's round trip.

- **The depth, the table and the bits (entry 82): three inequalities, and the depth comes out of the table.** Law 5:
  `J(d) = H·N + 8·V` (this pricing was superseded - see entry 145; the numbers below were measured under it and do not change); the tables cost 330,432 / 5,219,936 / 36,908,096 / 327,581,344 bits and `J` on the corpus's scale
  reads 55,645,971 / 50,191,997 / 74,704,935 / 363,617,227 - **argmin 2 as the table stands, 3 with a table at its
  information** (1 on the eval's scale). Depth three spends 36,908,096 bits of table to save 7,175,222 of data and loses
  24,512,938 against depth two. Law 6: the table's information is 48,167 / 603,472 / 4,084,259 / 18,300,740 bits, so the
  shape spends **6.86, 8.65, 9.04 and 17.90 times** what it must hold. Law 7: the empirical conditional entropy floors the
  bits at 3.9878 / 3.1323 / 2.5059 / 2.0314 a character, so the discount and the escape cost 0.1833 / 0.2588 / 0.3442 /
  0.6859 of a bit. `d = 3` is derivable only once the table holds its own information.
### 82. The depth, the table and the bits: three inequalities, and the depth comes out of the table
Rule: the user's order - the depth `d = 3` is a measured choice and must become a law: a derivation from the state law,
or an inequality that bounds the useful `d`, and if the constant cannot be derived, say why. The table and the bits the
same way: an inequality guides the size, not a measurement.
**Law 5, the depth.** A model at depth `d` costs the bits it spends on the data plus the bits it takes to write itself
down, `J(d) = H(d)·N + 8·V(d)`, and the useful depth is the argmin of `J`. (The pricing in this entry was superseded
by entry 145: a cell costs its read now. The numbers in this entry were measured under the old form and do not change.) By Law 2 the table can only grow with `d`
(the rows refine, so `rows_(d+1) >= rows_d` and `cells_(d+1) >= cells_d`) while the bits a byte can only fall, so a
deeper table pays only while the bits it saves on the data outweigh the bits it costs in the table.
Number, printed by the run, at the four depths: the table **330,432 / 5,219,936 / 36,908,096 / 327,581,344 bits**, the
data **55,315,539 / 44,972,061 / 37,796,839 / 36,035,883 bits on the corpus** (and 231,446 / 188,168 / 158,146 / 150,778
on the eval's 100,000 bytes), so `J` is **55,645,971 / 50,191,997 / 74,704,935 / 363,617,227** on the corpus's scale and
561,878 / 5,408,104 / 37,066,242 / 327,732,122 on the eval's. **The argmin is 1 on the eval's scale, 2 on the corpus's,
and 3 with a table that holds only its information.** Depth three costs **36,908,096 bits of table to save 7,175,222
bits of data**, so against depth two it loses **24,512,938 bits**: `d = 3` is not the argmin of `J` as the table stands.
**Law 6, the table.** Whatever its shape, the table holds two things and no more: which row each cell belongs to
(`d·log2(symbols)` bits a row) and how many times each cell was seen (`log2(symbols) + log2(count)` bits a cell). So its
information is at least `rows·d·log2(symbols) + sum over cells (log2(symbols) + log2(count))` bits, and the bytes the run
prints are what the shape actually spends - a table can be larger than its information and never smaller.
Number: the information is **48,167 / 603,472 / 4,084,259 / 18,300,740 bits** against the **330,432 / 5,219,936 /
36,908,096 / 327,581,344** the shape spends, which is **6.86, 8.65, 9.04 and 17.90 times** - the table at depth three
carries 4.08 million bits of information in 36.9 million bits of storage.
**Law 7, the bits.** The price is a probability (Law 3), so `-log2 P(x|s)` is a code length, and the expected code length
of any distribution is at least the empirical entropy of the data: `sum c·log2(T/c)` is a floor under the bits the model
spends, with equality exactly when the model's estimate is the empirical one.
Number: the floor is **3.9878 / 3.1323 / 2.5059 / 2.0314 bits a character** and the model reads **4.1711 / 3.3911 /
2.8501 / 2.7173**, so the discount and the escape cost **0.1833, 0.2588, 0.3442 and 0.6859 of a bit** at the four depths.
Verdict: **the depth is not a free constant, it is a consequence of the table's size.** With the table as it is, the law
gives depth two and says depth three throws away 24.5 million bits; with a table that holds only what Law 6 says it must
hold, the law gives **depth three** - 4,084,259 bits of table instead of 36,908,096, so `J` at depth three would be
41,881,098 against depth two's 50,191,997. So `d = 3` is derivable after all, but only as the argmin of an inequality
whose table term the model has not yet earned: the table is nine times its own information, and that waste is what makes
the depth look like a choice. The next step the laws point at is the table, not the depth.

- **The table that holds only its information (entry 83), and the depth becomes three.** Rows in context order, gaps in
  Elias gamma, a symbol in seven bits, a count in gamma, one index entry a block of eight rows: the tables fall to
  **9,792 / 115,384 / 701,704 / 2,610,680 bytes** and Law 6's ratio from 9.04 to **1.37 times** the information at depth
  three. The bits a character do not move (4.1711 / 3.3911 / 2.8501 / 2.7173), the speed falls to **234,065 / 316,742 /
  510,397 / 746,071 positions a second** against the array's 1,444,629 at depth three, and `J` on the corpus's scale reads
  55,393,171 / 45,895,133 / **43,410,471** / 54,930,875 - **argmin 3**, so the depth is derived. `TABLE=array` keeps the
  old shape for the comparison.
### 83. The table that holds only its information: the depth becomes three, and the price is the speed
Rule: the user's order after entry 82 - the laws say the fault is the table, so the table: a shape that holds what Law 6
says it must hold and no more, which row each cell belongs to and how many times it was seen, with no hash and no bitmap
over the context space. Then `J` at the four depths, and what the depth becomes when the table comes near its
information. If the shape loses time or bits a character, both numbers are printed together.
**The shape.** The rows are written in context order and a row is named by the gap from the one before it; every number
is written in Elias gamma, so a gap of one costs one bit, a count of one costs one bit, a symbol costs seven; a row
carries its cell count and its total, and each cell its symbol and its count. The only index is one entry a block of
eight rows, holding the context before the block's first row and the bit it starts at, which is what a lookup pays: a
binary search over the blocks and at most eight rows decoded.
Number, printed by the run: the tables are **9,792 / 115,384 / 701,704 / 2,610,680 bytes** against the array's 41,304 /
652,492 / 4,613,512 and depth four's 40,947,668 - **6.6 times smaller at depth three** and 15.7 times at depth four. Law
6's ratio falls from 9.04 to **1.37 times the information** at depth three, and from 17.90 to 1.14 at depth four: **1.63,
1.53, 1.37 and 1.14 times** at the four depths.
The bits a character are **the same to the digit**: 4.1711 / 3.3911 / **2.8501** / 2.7173, and 2.3145 / 1.8817 /
**1.5815** / 1.5078 a byte, top-1 11,558 / 18,934 / **24,665** / 27,038, medians 5 / 3 / **2** / 2 - the shape is a way of
writing the same table down, so nothing in the model moves.
The speed moves, and this is the price: **234,065 / 316,742 / 510,397 / 746,071 positions a second** against the array's
1,334,791 / 1,398,981 / 1,444,629 / 1,299,551 - **2.83 times slower at depth three**, because a lookup now decodes at
most eight rows of bits instead of reading a slice. The block's size trades the two: thirty two rows give 662,720 bytes
and 250,015 a second, eight give 701,704 and 491,737, four give 753,688 and 669,974; eight is the run's default.
**The depth the law gives: 3.** `J` on the corpus's scale is **55,393,171 / 45,895,133 / 43,410,471 / 54,930,875** at
the four depths with the packed table, so the argmin is **3** - and 3 as well with a table that holds only its
information. So `d = 3` is now derived and not chosen: it is the argmin of Law 5's inequality, and it only became the
argmin once the table held its own information, which is exactly what entry 82 predicted - 24.5 million bits of waste
was what made the depth look like a choice.
Verdict: **the table was the fault, and fixing it made the depth a law.** The shape carries 1.37 times its information
where the array carried 9.04, the bits a character do not move at all, the depth three comes out of the inequality
instead of a constant, and the price is 2.83 times the time. The array stays in the tree behind `TABLE=array` for the
comparison, and the default is the law's shape.

- **The model as three rules, and the gap is generalisation (entry 84).** Law 8: the update rule (a count raised by
  multiplying by `w`), the prediction rule (the discounted count with the mass given back as the alphabet's share), the
  selection rule (the greatest weight, ties by symbol order). Priced in sample on the corpus (`IN_SAMPLE=1`) the model
  reads **3.9878 / 3.1335 / 2.5201** against the floors 3.9878 / 3.1323 / 2.5059 - a gap of **0.0000 / 0.0012 / 0.0142** -
  so the eval's 0.3442 is generalisation and not redundancy. Sharing the shorter context's counts costs 115,384 bytes and
  923,072 bits of `J`, so it must save more than 0.07 of a bit a character to pay.
### 84. The model as three rules, and where the gap to the floor really is
Rule: the user's order after entry 83 - the next step is the algorithm, and it must be a law too: the update rule, the
prediction rule and the selection rule written down, not scattered experiments; the gap to the floor reduced without
adding a variable and without bringing back a large table; and everything measured on the 24 megabyte corpus with the
number and its cost in size and speed.
**Law 8, the model is three rules.** **The update rule**: seeing a symbol after a context raises that cell's count by one,
which is multiplying the digit's triple by `w` (Law 1), and changes nothing else. **The prediction rule**: the price of a
candidate is the row's discounted count with the removed mass given back as the alphabet's share (Law 3), and a row never
seen falls to the alphabet's share alone. **The selection rule**: the candidate is the one with the greatest weight, ties
broken by the symbol's own order, a comparison of two integers. Two things follow and the machine checks both: the
prediction rule is a probability over the alphabet for every row (Law 3, 0 of 55,486 positions break it) and the update
rule is the only place the state changes, so the model is a function of the counts and of nothing else. Everything else
in the run is measurement: the discount is Law 3b's argmin, the depth Law 5's, the table Law 6's, the bits held above
Law 7's floor.
**The gap, measured in sample.** The floor of Law 7 is the corpus's own empirical conditional entropy, so comparing it
with the eval's bits a character mixes two different things. Priced on the corpus itself with the corpus's own table
(`IN_SAMPLE=1`), the model reads **3.9878, 3.1335 and 2.5201 bits a character** at the three depths against the floors
**3.9878, 3.1323 and 2.5059**, which is a gap of **0.0000, 0.0012 and 0.0142 of a bit** - at depth one the model is the
empirical distribution exactly.
So the 0.3442 the eval pays at depth three is **not redundancy, it is generalisation**: the model is within 0.0142 of the
best any distribution over its own rows could do, and the rest of the gap is that the eval's contexts are mostly new.
The cost of the only change that can close it: an escape that shares the shorter context's counts needs the order two
table beside the order three one - **115,384 bytes more**, which by Law 5 adds 923,072 bits to `J` at depth three, from
43,410,471 to 44,333,543, still under depth two's 45,895,133. So the change is affordable in `J` if it saves more than
923,072 bits on the data, which is 0.07 of a bit a character on the corpus: that is the number it has to beat.
Verdict: **the price is not where the gap is.** The three rules are written and the machine holds them; the model is
0.0142 of a bit from its floor in sample and 0.3442 away on held-out data, so what is left is not tuning the price but
sharing statistics across contexts, and the law says what that sharing may cost before it stops paying.
- **The shorter context as the escape (entry 85): measured and thrown away.** Law 9 would give a row's removed mass
  back as the shorter row's own estimate; the price stays a probability (0 of 55,486 / 55,485 / 55,484 break it) but the
  eval reads **4.1711 / 3.3918 / 2.8509** against the plain 4.1711 / 3.3911 / **2.8501**, in sample it is identical
  (3.9878 / 3.1335 / 2.5201), and it costs 115,384 bytes, 923,072 bits of `J` and two thirds of the speed (185,087
  against 492,689 a second at depth three). The condition was 0.07 of a bit saved; it saves none, so it does not ship.
### 85. The shorter context as the escape: measured, and thrown away
Rule: the user's order after entry 84 - the escape falls to the shorter context's own estimate instead of the alphabet's
share, measured on the eval, with the condition stated before the run: it must save more than **0.07 of a bit a
character** on the corpus or the equivalent, and if it does not it is thrown away and the tree goes back.
**The law it would be.** Law 9: the prediction rule of Law 8 applied one order down - a row's removed mass is given back
not as the alphabet's share but as the shorter row's own estimate of the same symbol, which is the same three rules at
every order, so nothing new is added but the shorter table. The price becomes
`w(x) = (q·c(x) - p)·q'·T'·N + p·D·p'·... ` in the same shape as Law 3, with the shorter row's weights in place of the
frequencies, and it stays a probability: summing over the alphabet gives `(q·T - p·D)·q'·T'·N + p·D·q'·T'·N = q·T·q'·T'·N`,
the row's new denominator, and the machine confirms **0 of 55,486, 0 of 55,485 and 0 of 55,484** positions break it.
Number, printed by the run: the eval reads **4.1711, 3.3918 and 2.8509 bits a character** against the plain escape's
4.1711, 3.3911 and **2.8501** - at depth three the shorter context costs **0.0008 of a bit** instead of saving anything.
In sample on the corpus it reads **3.9878, 3.1335 and 2.5201**, the same to the fourth decimal as the plain escape, so
the change does not touch the model's fit at all and only moves the held-out reading the wrong way. What it costs: the
shorter table has to stay alive, **115,384 bytes more** at depth three and **923,072 bits more of `J`**, and the price
falls from **492,689 to 185,087 positions a second**, 2.66 times slower, because every candidate now reads two rows
instead of one.
Verdict: **thrown away.** The condition was more than 0.07 of a bit saved and the change saves nothing, costs 0.0008 of a
bit on the eval, 115,384 bytes, 923,072 bits of `J` and two thirds of the speed. The tree goes back to entry 84's state
and the switch does not ship. What the measurement says about the gap: it is not the escape's shape either - the escape
is already the right size, and the gap of 0.3442 at depth three is what the eval's new contexts cost, which no
re-arrangement of the same rows can pay.
- **Softmax on the same weights (entry 86): it cannot win, by arithmetic.** With `exp` from its own series and the same
  weights, depth three reads **7.7121 bits a character at beta = 1, 91.9216 at 100, 677.2314 at 1,000, infinite at
  10,000** against the linear price's 2.8501; top-1 and the median do not move. The linear price is already the normalised
  exponential of the log-weight, so a softmax over probabilities either flattens to uniform or collapses to one candidate.
  A softmax needs scores that are not already normalised: a learned matrix, not a re-arrangement. Nothing ships.
- **The table opened as a matrix in RAM (entry 88): the same bits, four times the speed.** The stored form stays the
  packed table (9,792 / 115,384 / 701,704 bytes) and the run opens the same cells into a matrix of 55,692 / 1,600,312 /
  **24,742,956 bytes**, a row 476 bytes, so a prediction is one row times the symbol's one-hot and a missing row is a row
  of zeros. The eval does not move: **4.1711 / 3.3911 / 2.8501 bits a character**, `LAW|11` **0 differences**. The speed
  goes from 213,784 / 303,713 / 512,378 positions a second to **2,436,816 / 2,340,322 / 2,164,595**, 4.2 times at depth
  three, and a little ahead of the dense array's 2,364,314 / 2,270,329 / 2,103,051.
### 86. Softmax on the same weights: measured, and it cannot win
Rule: the project owner asked for a matrix and a softmax, and the cheap experiment first - the same table and the same
counts, with the price a softmax over the same weights instead of the weight itself, `exp` by its own series and no
table and no library, normalised by the row's own denominator, measured on the eval at depth three with the speed cost,
and the old shape left as the default until the number came out.
**The shape.** `p(x) = exp(beta·w(x)/D) / sum over the alphabet of the same`, with `D` the row's denominator, the
largest weight factored out so the series only sees a number at most zero, and `exp` the sum of `x^k/k!` stopped when a
term falls under 1e-18.
Number, printed by the run at depth three: **7.7121 bits a character at beta = 1, 91.9216 at 100, 677.2314 at 1,000,
and infinite at 10,000**, against the linear price's **2.8501**. The ranking does not move - top-1 stays 24,665 and the
median stays 2 - because the ranking is the weights' own order and the softmax only re-weights the prices.
Verdict: **it cannot win, and the reason is arithmetic, not a bad choice of beta.** The linear price is already the
normalised exponential of the log-weight: `w(x)/sum w = exp(ln w(x)) / sum exp(ln w(y))`. So a softmax over the same
weights with any other score is a different model, and the weights are not scores that want a temperature - they are
probabilities, spread over several orders of magnitude, and exponentiating a probability that is already the answer
either flattens it toward uniform (beta = 1, 7.7121 against the alphabet's own 6.9) or sharpens it into a single
candidate and prices everything else at tens of bits (beta = 100 and up). A softmax can only pay if the numbers it
exponentiates are **scores that are not already normalised**, which is exactly a learned matrix - the next step the owner
named, and this measurement says the step is not a re-arrangement of the price but a new set of scores.
Nothing ships: the switch stays out of the tree and the default is the linear price, as ordered.

- **The context's base, and the two readings of the ring's attention (entry 91).** `context_of` built the context on a
  constant base of 128 while the presence map is the alphabet to the depth, and at 38 symbols it read past the end; the
  constant is gone and a cell's key takes its stride from the alphabet. The model's own numbers are unmoved: **4.1711 /
  3.3911 / 2.8501 bits a character**, top-1 11,558 / 18,934 / 24,665, medians 5 / 3 / 2, `LAW|11` 0 differences, 2,506,869 /
  2,411,780 / 2,207,106 positions a second. The first reading re-measures at **2.9917** (0.1416 worse than depth three) with
  top-1 23,619 at 847,385 positions a second; the second reading at **6.0110 / 5.4560 / 5.2066 / 5.0817** over windows one
  to four with top-1 8,254 / 9,420 / 9,693 / 9,693. Both stay behind their switches.
### 88. The table opened as a matrix in RAM: the same bits, four times the speed
Rule: the project owner asked for the matrix and the multiplication - the storage stays packed, the run opens a matrix in
RAM, and a prediction is a row of that matrix times the symbol's one-hot vector, with a missing row a row of zeros.
Measured: the eval's bits must not move, the speed must come back to the dense array's or better, and the RAM is reported.
**The shape.** `Matrix`: `counts` of rows by 117, `totals`, `cells`, in the compact index's order; a row is 476 bytes. The
presence map is the table's own compact bits, so a context with no row is a row of zeros, a row of zeros has no mass, and
the price falls back to the alphabet's own counts exactly as the packed lookup did.
Numbers, printed by the run on the same corpus and eval (slice24 sha256 e5059a34..., 23,900,000 bytes; w100k24 sha256
ed769325..., 55,488 characters), default depth three, no environment set:
- bits a character **4.1711 / 3.3911 / 2.8501**, top-1 11,558 / 18,934 / 24,665, medians 5 / 3 / 2 - the same numbers to
  the digit, and `LAW|11` prints **0 differences** at every depth.
- the matrix in RAM: **55,692 / 1,600,312 / 24,742,956 bytes** at depths one, two and three.
- the stored form stays the packed table: **9,792 / 115,384 / 701,704 bytes**.
- speed: **2,436,816 / 2,340,322 / 2,164,595 positions a second**, against the packed reader's 213,784 / 303,713 / 512,378,
  so **4.2 times at depth three** and 11.4 times at depth one; the dense array is 2,364,314 / 2,270,329 / 2,103,051, so the
  matrix is a little ahead of it as well.
- build 0.23 / 0.26 / 0.33 s, price 0.02 / 0.02 / 0.03 s.
The price of the RAM is the trade: 24.7 MB at depth three against 701,704 bytes stored, which is what the merge was for.
The merge's patch is dropped for now - its packed reader crashed after a merge - and the matrix takes that reader off the
path, so the question can come back on its own terms.

- **The binary talks, and the ring's softmax priced (entry 92).** `talk` reads a prompt from stdin, takes it in and carries
  on, one character at a time on the stream's own price; asked with `printf 'وقال إن'` it answers `المعنى` and repeats it,
  because a deterministic argmax over a four-symbol state closes the loop. The owner's softmax - score a multiplication, the
  exponential by repeated squaring, the row normalised by a multiplication by the sum's conjugate - reads **23.6486 bits a
  character** against the model's 2.8501, top-1 **1,390 of 55,484**, with **one division per position** (55,484 for 55,484)
  at 864,046 positions a second. Behind `W=1`; the default run is untouched.
### 91. The context's base, and the two readings of the ring's attention
Rule: the owner's second reading of the attention - the aggregate point is the state and the price comes out of it - and the
gate's crash in the first one, which was not in the attention at all: `context_of` built the context on a constant base of
128 while the presence map is sized by the alphabet to the depth, so at thirty eight symbols the run asked for word 3604 of
a map of 858 and fell over. The constant is gone from the tree: a cell's key takes its stride from the alphabet
(`symbol_bits`), and the packed table writes a symbol in as many bits as the alphabet needs, so one derived number serves
both.
**The fix and the base numbers.** With the base taken from the table, every number the model had is unmoved: **4.1711 /
3.3911 / 2.8501 bits a character**, 2.3145 / 1.8817 / 1.5815 bits a byte, top-1 11,558 / 18,934 / 24,665, medians 5 / 3 / 2,
`LAW|11` 0 differences at every depth, and 2,506,869 / 2,411,780 / 2,207,106 positions a second. Nothing was reading a wrong
cell: the wrong base was only in the attention's own path.
**The first reading, re-measured.** With the context right, the ring-product mixture reads **2.9917 bits a character** and
1.6600 bits a byte against depth three's 2.8501 and 1.5815 - **0.1416 of a bit worse** - with top-1 **23,619 of 55,484**
against 24,665 and **847,385 positions a second** against 2,207,106. The 5.1285 this entry would have carried before the fix
was the wrong context and not the attention.
**The second reading.** The aggregate point as the state, the price the count over one plus the metric between the aggregate
and the symbol's point: **6.0110 / 5.4560 / 5.2066 / 5.0817 bits a character** at windows one to four (3.3354 / 3.0274 /
2.8891 / 2.8197 bits a byte), top-1 8,254 / 9,420 / 9,693 / 9,693 of 55,486 / 55,485 / 55,484 / 55,483, and 1,355,039 /
1,349,729 / 1,354,979 / 1,356,328 positions a second. At the model's own window of three the loss is 2.3565 bits a character.
The window is bounded by the model's depth, which Law 5 gives as three; the curve is printed for one to four so the bound is
visible and not assumed.
Verdict: the first reading is close and still behind; the second throws the context away and cannot compete. Both stay
behind their switches (`ATT=1`, `ATT2=1`), the default run is unchanged, and the numbers above are the ones it prints.

- **The agent loop (entry 93).** `agent` reads a request on stdin, picks an action by a rule - `read`/`اقرأ` a file,
  `run`/`شغّل` a command, otherwise reply - puts the result back into the context and answers in the model's words. Asked
  `اقرأ /tmp/corpus/w100k24.txt` it read 100,002 bytes, kept 2,000 characters and answered `ما`; asked `شغّل ls /tmp/corpus` it
  ran the command, took its 40 bytes and answered `ممم...`. No external tools and no libraries: the rule decides, the model
  speaks.
### 92. The binary talks, and the ring's softmax priced
Rule: the owner's form for the attention - the score a multiplication in the ring, the exponential by repeated squaring at a
fixed scale, the row normalised by a multiplication by the sum's conjugate so that one integer denominator is the only
division - and then a command line that takes words on stdin and carries on.
**The command.** `talk`: the prompt is read from stdin, taken into the state as text of the model's own, and the run carries
on one character at a time, each one the highest-priced symbol, the state taking in what it has just said. No new rule: the
price is the stream's own - the deepest row the state holds, its discounted counts, the removed mass given back through the
symbol's own share.
The command, the prompt and the answer, on the corpus (slice24 sha256 e5059a34..., 23,900,000 bytes):
`printf 'وقال إن' | CORPUS=... labeed talk` answers `SAID| المعنى المعنى المعنى ...` and goes on saying the same word. The
answer repeats because the model is deterministic: the highest-priced symbol after its own text is the same one every time,
and a four-symbol state closes the loop after one word. That is the model's own answer, not a fault of the command.
**The ring's softmax, priced.** `W=1`: the score is the row's count times the aggregate's product with the symbol's own
point, the exponential is repeated squaring at a scale of 2^40 with a shift of 16, the row's sum is a point of the ring, and
the normalisation is a multiplication by that point's conjugate, whose product with the point is the one integer denominator.
On the eval at depth three: **23.6486 bits a character** and 13.1221 bits a byte against the model's 2.8501 and 1.5815;
top-1 **1,390 of 55,484** against 24,665; **55,484 divisions for 55,484 positions**, one per position as asked; 65 positions
fell back; **864,046 positions a second**. Without the conjugate - the row divided by the plain sum of the exponentials - the
same shape reads 13.9101 bits a character and 21,875 of 55,484.
Verdict: it loses by twenty bits a character, and the reason is the score's scale. A count times the real part of a ring
product runs to hundreds of thousands, so the exponential underflows for every symbol but a handful and the row's
distribution is one spike; the model's own price is the counts over the row's total, which is already the normalised
exponential of the log-weight. It stays behind `W=1`; the default run and its numbers are untouched.

- **The price without a reciprocal (entry 94).** `log2(norm) - log2(Re(exp_x · conj(S)))` and no reciprocal anywhere: the
  path divides nothing, **0 divisions for 55,484 positions**, and the number does not move - **23.6497 bits a character**
  against the model's 2.8501, top-1 1,395 of 55,484, 929,064 positions a second. The second reading re-measured at
  **6.0110 / 5.4560 / 5.2066 / 5.0817** over windows one to four. The reciprocal was not the cause.
### 93. The agent loop: a rule picks the action, the model says the words
Rule: the binary should work at least like an agent - a request on stdin, an action chosen from a small fixed set by rules
and not by training, the action's result back in the context, and a reply in the model's own words, with no external tools
and no libraries.
**The loop.** `agent` reads the request from stdin. Three actions and no more: `read` or `اقرأ` takes the word after it as a
path and reads the file; `run` or `شغّل` takes the rest of the line as a command and runs it through `sh -c`; if neither word
is there, no action is taken and the model replies on its own. Whatever comes back - the file's first 2,000 characters, the
command's stdout - is appended to the context, and the model speaks from the whole of it: the same state and the same price
as `talk`, one definition.
The command, the request and what it did, on the corpus (slice24 sha256 e5059a34..., 23,900,000 bytes):
`printf 'اقرأ /tmp/corpus/w100k24.txt' | CORPUS=... labeed agent` prints
`STEP|1|the rule read the file /tmp/corpus/w100k24.txt|100002 bytes came back, 2000 characters kept` and then `SAID|ما`.
And `printf 'شغّل ls /tmp/corpus' | CORPUS=... labeed agent` prints
`STEP|1|the rule ran the command ls /tmp/corpus|40 bytes came back, 40 of them stdout` and then `SAID|مممم...`.
The words are the model's and they are poor, because a four-symbol character state cannot answer a question; what the loop
adds is the action: the rule reads and runs, the result lands in the context, and the reply is the model's continuation of
it. Nothing external is called and no library is linked.

### 94. The price without a reciprocal: log2 of the norm less log2 of the real part
Rule: the row's price straight from the integers - `log2(norm) - log2(Re(exp_x · conj(S)))` - with no reciprocal anywhere, so
the prediction path divides nothing at all, and the two readings reported again beside the model's 2.8501.
**The change.** The reciprocal at a fixed scale is gone: the row's denominator is the norm of the sum, each symbol's numerator
is the real part of its exponential's product with that sum's conjugate, and the price is the difference of their logarithms.
The run counts the divisions it takes: **0 for 55,484 positions**.
**The numbers.** `W=1`: **23.6497 bits a character** and 13.1228 bits a byte, top-1 **1,395 of 55,484**, 65 positions fell
back, **929,064 positions a second**. The shift moves nothing that matters: 16 gives 23.6497, 32 gives 23.6497, 44 gives
23.6486.
**The second reading, re-measured.** `ATT2=1`: **6.0110 / 5.4560 / 5.2066 / 5.0817 bits a character** at windows one to four
(3.3354 / 3.0274 / 2.8891 / 2.8197 bits a byte), top-1 8,254 / 9,420 / 9,693 / 9,693, at 1,313,230 / 1,356,002 / 1,262,886 /
1,357,816 positions a second.
Verdict: the reciprocal was not the cause - the number is the same without it - so what breaks the row is upstream. The
ring's real part is signed: a symbol whose product points the other way has no probability at all and is clamped to zero,
and the norm of a sum of 117 exponentials is far larger than any single term, so the price charges the whole row for each
symbol. A distribution whose parts can be negative cannot be a probability without a rule that makes them non-negative
first; the model's own price never leaves the positive integers.

### 95. The three coordinates and the sum of their squares
Rule: the owner's shape - the point has three coordinates that sum to zero, the negative is an ordinary coordinate and not a
sign, the dual carries the part that is updated, the score is the sum of the squares of the three coordinates (always
positive, and twice the metric `a² - a·b + b²`), so nothing negative is clamped, no conjugate is needed and the path divides
nothing at all. Measured on W and on the second reading, beside the model's 2.8501.
**The shape as built.** The product of the aggregate with a symbol's point is a point `(x, y)` with the third coordinate
`-x - y`; the score is `x² + y² + (x + y)²` times the row's count; the exponential is repeated squaring at a scale of 2^40;
the price is `log2(the row's sum) - log2(the symbol's own exponential)`. No reciprocal and no division: the run counts **0
divisions for 55,484 positions**.
**The numbers.** `W=1`: **15.4901 bits a character** and 8.5952 bits a byte, top-1 **18,168 of 55,484**, 65 positions fell
back, **1,741,907 positions a second**. The shift changes nothing: 8, 16 and 24 all give 15.4901 and 18,168. The second
reading is unchanged at **6.0110 / 5.4560 / 5.2066 / 5.0817** over windows one to four, top-1 8,254 / 9,420 / 9,693 / 9,693.
Beside the model's **2.8501**: the first reading 2.9917, the second 5.2066 at its third window, this one 15.4901.
**Does the weight follow the size or the accuracy?** The size, and the numbers say it plainly. The score grows with the
point's magnitude - the sum of squares of a product of two codes - so the softmax orders the symbols by how large their codes
are, not by how often they followed this context: top-1 falls from 24,665 to 18,168 while the bits rise from 2.8501 to
15.4901, and the second reading shows the same thing at the level of the rows, its weight being the aggregate's own metric and
its best window still 2.36 bits behind the single depth it is trying to beat. A weight that is to steer a price has to be
measured against what happened; the metric of a point measures the point.

### 96. The score on the counts: the attention closes, and the count keeps the price
Rule: the last attempt before closing the attention - the score between two positions taken from their counts in the table, the
counts multiplied, so the magnitude measures how often a symbol followed a context and not how large its code is. If it loses,
the attention path closes behind its switch and the count keeps the price.
**The shape as built.** The score of a symbol is its cell's count times the row's own total - a multiplication of the two
counts the table already holds - the exponential is repeated squaring, and the price is the difference of the logarithms of the
row's sum and the symbol's own. No reciprocal and no division: **0 divisions for 55,484 positions**.
**The numbers.** `W=1`: **13.0943 bits a character** and 7.2658 bits a byte, top-1 **24,663 of 55,484** - the model's own
24,665, because the largest count is the model's own choice - 65 positions fell back, 0 divisions, and the shift does not
rescue it: 8 gives 13.0950, 16 gives 13.0943, 24 gives 13.0943, 36 and 40 give 13.0943, 44 gives 13.1141, and 48 to 56 give
13.1144.
Beside the model's **2.8501**: the first reading 2.9917, the second 5.2066 at its third window, the coordinates 15.4901, and
the counts 13.0943.
**The verdict.** It loses by 10.24 bits a character while its top-1 is the model's own, and that pair says what is wrong: the
order of the counts is right and their spacing is not. The model's price is the count over the row's total, which is a
probability; a softmax over the count times the total multiplies the row's total into every score, so the exponential sees
numbers around ten to the tenth and collapses to a spike whatever the shift, and the price then charges the whole alphabet for
every symbol that is not the spike. A softmax cannot improve a distribution that is already the normalised exponential of the
log-weight; it can only re-space it, and this spacing is worse. The attention path is closed: `ATT`, `ATT2` and `W` stay
behind their switches, the default run is the counts, and the log keeps the four measurements so the door is shut with the
numbers in hand.

### 97. Law 5 in the two shapes the owner named: the state's bits give four, the memory gives one
Rule: the owner corrected the definition of the model's variables - a word is a list of symbols over the alphabet, so the
model's variables are the state, the depth's symbols and the counter, and the table is data and not variables - so the depth is
read two ways: `V` as the state's own bits, and the memory as a separate limit at eight bits a byte. Neither changes the run's
default.
**The numbers**, printed by the run on the corpus (slice24 sha256 e5059a34..., 23,900,000 bytes; w100k24 sha256 ed769325...,
55,488 characters), `DEPTHS=4`:
- the state's bits: 37 / 44 / 51 / 57 bits at depths one to four, so `J` is **231,483 / 188,211 / 158,196 / 150,835** on the
  eval's scale and **55,315,575 / 44,972,105 / 37,796,889 / 36,035,941** on the corpus's. The law gives **depth four on both
  scales**.
- the memory at eight bits a byte: the matrix is 55,692 / 1,600,312 / 24,742,956 / 158,069,128 bytes, so `J` is **676,982 /
  12,990,664 / 198,101,794 / 1,264,703,802** on the eval's scale and **55,761,075 / 57,774,557 / 235,740,487 /
  1,300,588,907** on the corpus's. The law gives **depth one on both scales**.
**What the two shapes say.** The state is cheap and the table is expensive: with `V` the state's bits, every depth pays - the
data falls by 17.5 million bits from one to three and by 1.76 million from three to four, while the state grows by 7 bits a
depth - so the deepest depth the run can build wins, and the default stays three until the owner says otherwise. With the
memory as a limit, the table at depth three is thirty five times its stored form and the law stops at one. The two answers are
not in conflict: they are the law applied to the variables and to the machine.

### 98. Every number the run can be steered by is a name
Rule: the owner's rule - anything that can be adjusted, and any number that could be a named variable, is a named variable;
no number is left loose in the code. The run's behaviour is not to change: the numbers stay the same, the names are new.
**What was loose.** Nineteen places held a number the run could be steered by, and they are now eight names:
`SCALE_BITS` (the fixed point the exponential is held at, 40), `SQUARING_ROUNDS` (the rounds of squaring, 16),
`DEFAULT_ORDER` (the stream's context, 4), `DEFAULT_DEPTH` (the depth the run starts at, 3), `DEFAULT_SAY` (how much `talk`
says, 200), `KEPT_CHARACTERS` (how much of a result the agent keeps, 2,000), `TINY` (the divisor that keeps a timing from
dividing by zero, 1e-9) and `BITS_A_BYTE` (the bits a byte is counted at, 8). The eight names sit together at the head of the
model, so the run's dials are read in one place.
**What stays a number, and why.** The zero, the one and the two of counting and of bit arithmetic, the six and the three of the
point's own algebra, the sixty four of a word and the sixty three of its mask: those are the machine's and the algebra's, not
the run's, and naming them would hide them rather than show them.
**And Law 5's memory.** With the owner's decision that memory is counted on the stored form and not on the form the run opens
at work, `J` counts the packed table again: the law gives **depth one on the eval's scale and depth three on the corpus's**,
which is the depth the run already uses, and the matrix stays the working shape whose size `LAW|11` prints.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, and the default run reads **4.1711 /
3.3911 / 2.8501 bits a character** exactly as before the sweep.

### 99. Two tiers of memory: the recent window read as it stands, the rows that pay for themselves kept, the routine dropped
Rule: the owner's rule - the memory is read whole for the last three days, what matters is kept in the memory, and the routine
goes. The filter is a law and not a number: a row of the table older than the window is permanent when the bits it saves on its
own occurrences are at least the bits it costs to store - the cost is the name of its context and, a cell at a time, a symbol
and a count, which is the measure Law 6 prints, and the saving is the price the symbol's own frequency gives it less the price
the row gives it - and it is routine when it does not pay. Both sides are read off the table the run already holds, so nothing
is written in. The command is `memory`, `WINDOW` is the recent tier in characters, and the run's default does not change.
**The numbers**, at depth three, on `slice24` (sha `e5059a34...`, 23,900,000 bytes) and `w100k24` (sha `ed769325...`, 55,488
characters), seed 11:
- no recent window, the permanent memory alone: **19,780 of 51,981 rows pay for themselves**, 229,202 of 332,078 cells are
  kept, the memory is **477,592 bytes** against 701,704 for the whole stream, and the price is **2.8825 bits a character**,
  1.5995 a byte, top-1 24,490 of 55,484, median 2, 1,619 positions fell back, **2,043,708 positions a second**.
- window 100,000: 11,028 permanent and 10,893 recent rows, 510,264 bytes, **2.8669 bits a character**, top-1 24,595, 912 fell
  back.
- window 1,000,000: 4,805 permanent and 24,209 recent rows, 574,784 bytes, **2.8533 bits a character**, top-1 24,655, 247 fell
  back.
- window 5,000,000: 1,056 permanent and 43,438 recent rows, 668,608 bytes, **2.8507 bits a character**, top-1 24,662, 86 fell
  back.
- the whole corpus, nothing dropped: 51,981 rows, 701,704 bytes, **2.8501 bits a character**, top-1 24,665, 65 fell back -
  the default run's own number, which is the check that the two tiers cost nothing when they drop nothing.
**What it says.** The routine is 32,201 of the 51,981 rows and it is nearly free to drop: the memory falls from 701,704 bytes
to 477,592, a third of it, for **0.0324 bits a character**. The window is the dial between the two, and over the whole range it
moves the price by at most 0.03 of a bit.
**The speed, honestly.** The `memory` command prices a position by binary search over the kept cells, where the default run
prices it out of the matrix it opens at work, so its positions a second are not the default's 2,257,405. Inside the one command,
dropping the routine is a gain: 1,899,360 positions a second with nothing dropped against 2,043,708 with the routine gone.
**The clock.** The model has no clock, so three days is the window in characters at whatever rate the stream carries; the
`SETTINGS` line prints the rate it was given - `WINDOW / 3` characters a day - rather than assuming one.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run still **4.1711 / 3.3911
/ 2.8501 bits a character**, and `memory` runs at every window above.

### 100. The window in days: the price of a day named once, the clock carried by the symbol, the permanent memory dated
Rule: two decisions of the owner. The window is days and not characters, and the price of a day is a named number,
`CHARACTERS_A_DAY` 20,000, so the window is three days, 60,000 characters, and changing the price changes the window with no
code changing. And the time enters with the symbol: every symbol takes the time it came with, the recent window is the last
three real days, and the permanent memory keeps its date so an old row that matters is not dropped. The corpus carries no clock,
so the corpus path stays in characters.
**What was built.** `CHARACTERS_A_DAY` (20,000) and `SECONDS_A_DAY` (86,400) at the head of the model, `characters_a_day()` and
`now_seconds()` as the only readers of the clock, a row that carries where it was last seen and when, `tiers_in_place` applied
twice in the speaker - once to the text and once again after the text from outside is in - and `talk` passing the moment it
reads while `agent` passes the last time the file it read was written.
**The numbers.**
- `memory` at the default price, 60,000 characters: 12,674 permanent and 8,531 recent rows of 51,981, 30,776 routine dropped;
  241,532 of 332,078 cells; 499,960 bytes of memory against 701,704 for the whole stream; **2.8708 bits a character**, 1.5929 a
  byte, top-1 24,568 of 55,484, median 2, 1,087 positions fell back.
- the default run, which carries no time, does not move: **4.1711 / 3.3911 / 2.8501 bits a character**, and the TIER lines over
  the corpus report 0 permanent rows carrying a time.
- `talk` on `وقال إن` at SAY=80 says the same eighty characters before and after the tiers, byte for byte:
  ` المعنى المعنى ...` - the routine it drops is not the routine it was reading.
- `agent` on `اقرأ /tmp/corpus/w100k24.txt` at SAY=60 says `ما` and fifty eight spaces, before and after.
- `agent` on `شغّل ls /tmp/corpus` at SAY=40 says forty `و`, before and after.
- the clock cuts when a text arrives with an older time: the same file written ten days ago drops 113 / 883 / 1,306 rows at
  levels two to four and answers sixty diacritics instead of `ما`.
**The honest limit.** Inside one run everything read from stdin arrives at one moment, so the clock only cuts text that comes
with an older time, which today is a file's own writing time. Across days the memory would have to be kept between runs, and
this run does not keep it: the date is carried and printed, and nothing yet is older than the moment the run started.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run 4.1711 / 3.3911 / 2.8501,
`memory` at the default price, and the three requests above.

### 101. The memory between the runs, packed to what the next run cannot work out for itself
Rule: three things the owner asked for. The memory is written to disk with the moment each row was last seen and read back at
the start of the next run, so what was learned is not learned again, and a row older than three days that does not pay for
itself is dropped at the read while a row that pays stays with its date. The file is to be small. And `WINDOW`, which had been
left accepted and ignored, is to be read rather than swallowed.
**What was built.** `MEMORY_PATH`, `/tmp/labeed-memory.bin`, or the path the run is given in `MEMORY`; `load_memory` checks the
four bytes and the version and reads the state back; `save_memory` writes it, stamping a row that carries no time with the
moment of the write; `NOW` lets a run be shown a later day; and `price_of_a_day` reads `CHARACTERS_A_DAY`, or `WINDOW` as a
price of a day - `WINDOW=90000` is a day of 30,000 - and the run prints which of the three it used.
**What was taken out of the file.** The row's total, because it is the sum of the row's cells. The place the row was last seen,
because no row that carries a time is ever judged by it. The widths: every number is written seven bits at a time, a context is
written as the gap from the row before it, a cell as one number holding the gap from the symbol before with the low bit saying
whether the count is one or whether a second number follows, and the moments as gaps from the oldest row written. Nothing the
next run needs was removed, and no count and no word changed.
**The numbers.**
- the first run counted 1,206,992 rows and 3,469,285 cells from the text, kept 169,500 rows and 1,197,342 cells after the two
  tiers, and wrote **2,661,778 bytes** - against **15,682,180** for the same state written at fixed widths, so the file is
  **5.89 times** smaller.
- the second run read the same **169,500 rows and 1,197,342 cells** back, dropped nothing, and answered the same eighty
  characters: ` المعنى المعنى ...`, byte for byte. It took **745 ms** against **6,659 ms** to count the text.
- the same run ten days later: 106 / 3,855 / 14,723 rows dropped at levels two to four, **18,684 rows gone**, 150,816 left,
  and the file **2,453,364 bytes**. The answer did not change.
- the default run does not move: **4.1711 / 3.3911 / 2.8501 bits a character**, and `memory` at the default price reads
  **2.8708** with 499,960 bytes of the 701,704.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run 4.1711 / 3.3911 / 2.8501,
`memory` 2.8708, the three runs above, and a diff of the run before the packing against the run after it: the only lines that
move are the clock and the byte count of the file.
**The half-written file, and the two repairs.** A memory file that is cut in the middle is the state a run leaves when it is
killed while writing, and it was a crash: `load_memory` wrote into the caller's rows and cells as it read, so a file that ran
out in the middle returned nothing while leaving the part that had arrived, the text was then counted on top of that part, and
`tiers_in_place` panicked on a cell naming symbol 38 of an alphabet of 38 - exit 101, on every truncated length tried, and
`std::fs::write` truncates before it writes so the state was reachable. Two repairs, both in the code: `load_memory` reads into
rows and cells of its own and hands them over only when the whole file has been read and every cell's symbol is inside the
alphabet the file itself carries, so a file that fails leaves no memory at all; and `save_memory` writes beside the name and
moves the file onto it, so the memory on the disk is always a whole file, the one before the write or the one after it. The
`MEMORY` lines also print where the path came from, so the run says when it is writing the default file. Truncated at 1,000 /
10,000 / 50,000 / 100,000 / 200,000 / 224,100 bytes: exit 0 at every length, and the build that follows reads 47,446 rows and
127,796 cells on my corpus, the same as a first run with no file at all.
**The checks the file is held to.** A cell's symbol is stored as the gap from the symbol before it, so one bad byte can carry a
symbol past the alphabet - the lane saw 21 of 25 corrupted positions crash with `the len is 117 but the index is 32014` - and a
cell's count is a number that can be pushed out of its range the same way. So the file is read against four conditions and any
one of them failing is no memory at all: a cell's symbol is inside the alphabet, a cell's count is at least one (the second
number is checked before it is added to two, so it cannot wrap), the reader has reached the last byte of the file, and the write
went beside the name and was moved onto it. On my corpus, 25 memory files each with one byte overwritten at a random position:
**no crash at any of them**, 19 refused and built from the text again, and 6 that stayed inside every range and were read as
they stood - the format carries no checksum, so a byte that lands inside every bound cannot be told from a true one, and closing
that needs a hash in the header and not another bound.

### 102. The run's default depth is four
Rule: the owner's decision - increase the context, so `DEFAULT_DEPTH` is four and the run starts at four symbols of context.
Nothing else moves: the speaker's context is `ORDER`, which is four already, and the default's price is the same.
**The numbers**, on `slice24` (sha `e5059a34...`, 23,900,000 bytes) and `w100k24` (sha `ed769325...`, 55,488 characters),
seed 11:
- depth three: **2.8501 bits a character**, 1.5815 a byte, top-1 24,665 of 55,484, median 2, 65 positions fell back, 701,704
  bytes of stored table, 2,312,614 positions a second.
- depth four: **2.7173 bits a character**, 1.5078 a byte, top-1 **27,038 of 55,483**, median 2, 632 positions fell back,
  **2,610,680 bytes** of stored table, **1,735,628 positions a second**. The matrix the run opens at work is 158,069,128 bytes,
  its 332,078 rows holding 1,116,956 cells of the 187,388,721 the depth could name.
- so the fourth symbol buys **0.1328 of a bit a character** and 2,373 more top-1 positions, and costs **1,908,976 more stored
  bytes** and a quarter of the speed.
- the two tiers at the default price, 60,000 characters, at depth four: 40,309 permanent and 20,020 recent rows of 332,078,
  271,749 routine dropped, 471,421 of 1,116,956 cells kept, **1,009,640 bytes** of the 2,610,680, and **2.8763 bits a
  character** - worse than depth three's 2.8708, because at four the filter keeps a smaller share of a much larger table.
- the law's own answer on the stored table is depth one on the eval's scale and three on the corpus's; on the state's bits it
  is four. The run's default is the owner's four.
- `talk` and `agent` say the same words as before, because the speaker's context did not change: `وقال إن` gives the same
  eighty characters, `اقرأ /tmp/corpus/w100k24.txt` gives `ما` and fifty eight spaces, and `شغّل ls /tmp/corpus` gives forty
  `و`.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run at four with the four
DEPTH lines above, `memory` at the default price, and the three requests.

### 103. The second path: a matrix learned by multiplication alone, and the counts still win
Rule: the owner asked for a matrix beside the counts and then narrowed it - no descent, no ready-made exponential, no table and
no library: the outer product `W += x·y` at every position, `x` the point of the context and `y` the point of the symbol that
came next, both of them points of the ring and neither a one-hot; the prediction `W·x`; and the row normalized once, with the
softmax's own division allowed because division is multiplication and addition and not a new operation.
**What was built.** The command `learn`: the same corpus, the same eval, the same four symbols of context. A symbol's point is
the ring's own point of its code, a context's point is the sum of its symbols' points, the matrix is four integers, and all of
the learning is a sum of products. The softmax is the model's own exponential, built by squaring, over the scores scaled so the
row is about thirty two nats wide.
**The numbers**, on `slice24` (sha `e5059a34...`, 23,900,000 bytes, 117 symbols) and `w100k24` (sha `ed769325...`, 55,488
characters):
- the matrix after 13,150,015 positions: 19,483,840,399 / 8,436,253 / 8,176,510 / 35,997, learned in 0.08 s.
- the eval with the softmax: **20.9788 bits a character**, 11.6407 a byte, top-1 **15 of 55,483**, 64 bytes of weights,
  408,066 positions a second.
- the same matrix with the row shifted and divided once and no exponential: **9.5594 bits a character**, 5.3043 a byte, top-1
  the same 15 of 55,483, 2,748,234 positions a second.
- the counts at the same depth: **2.7173 bits a character**, 1.5078 a byte, top-1 27,038 of 55,483, 2,610,680 bytes of stored
  table, 1,735,628 positions a second.
**Which won.** The counts, and not narrowly. The softmax is worse than the plain row because a row of four numbers ranks the true
symbol near the bottom, and a probability distribution that is sharp about a wrong ranking pays for it: the true symbol's
exponent is about thirty two nats down. Neither reading is within six bits of the counts.
**Why it cannot be otherwise.** Four numbers are all the second path has: `W` is a rank two picture of what a context does to
the next symbol, and the picture is nearly flat. For the path to have capacity, `x` and `y` have to be wider than one point -
the natural next is `x` the inner products of the context's point with every symbol's point, and the same for `y`, which makes
the matrix 117 by 117, 13,689 numbers, and the update a real outer product - about a hundred and eighty thousand million
multiply-adds for one pass at this corpus, a different order of work that is not measured here.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run 4.1711 / 3.3911 / 2.8501
/ 2.7173, and `learn` above.

### 104. The second path widened: the alphabet by the alphabet, learned by the outer product
Rule: the owner widened the matrix. `x` is a hundred and seventeen numbers, one for each symbol: the closeness of that symbol
to the point of the context, the distance being `a² - a·b + b²` on the difference of the two points. `W` is the alphabet by the
alphabet, the learning is the outer product `W += y·x` at every position with `y` the row of the symbol that came next, the
prediction is `W·x`, and the row is normalized once. The learning has no descent and no exponential in it; the price has one, the
model's own, built by squaring from no table and no library.
**The numbers**, on `slice24` (sha `e5059a34...`, 23,900,000 bytes, 117 symbols) and `w100k24` (sha `ed769325...`, 55,488
characters), four symbols of context:
- 13,150,015 positions, 117 by 117 weights, **219,024 bytes**, learned in **3.79 s**.
- the eval with the row shifted and divided once: **4.9912 bits a character**, 2.7695 a byte, top-1 **10,048 of 55,483**,
  113,023 positions a second.
- the same matrix under the model's own softmax over a row made thirty two nats wide: 18.1292 bits a character, 10.0596 a byte,
  the same top-1, 92,128 positions a second. The width is a choice and not a law, so that number is the choice's.
- the counts at the same depth: **2.7173 bits a character**, top-1 **27,038 of 55,483**, 2,610,680 bytes, 1,735,628 positions a
  second.
**What the widening did.** Top-1 went from 15 to 10,048 - the matrix now ranks - and the price is still 2.27 bits a character
behind the counts. A sum of closenesses is a kernel over the points, and what is being predicted is a count of what followed
what.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run 4.1711 / 3.3911 / 2.8501 /
2.7173, and `learn` in both readings.

### 105. The three together: attention, the matrix and the softmax, and they still do not reach the counts
Rule: the owner asked for the three in one path - an attention weight for every position of the context, multiplied in, the
weights divided so they come to one, the state the weighted sum of the positions' points, the matrix `W·x` learned by the outer
product, and a softmax on the output.
**What was built.** Every position of the context is weighted by its closeness to the point of the whole context; the weights are
divided to one; the state is the weighted sum of the positions' points; `x` is the closeness of every symbol to that state; `W`
is the alphabet by the alphabet, `W += y·x` with `y` the row of the next symbol; the output is `W·x` under the model's own
softmax. Every path stays in the tree behind its own switch, and the default is still the counts.
**The numbers**, the same corpus, the same eval, the same four symbols of context:
- 13,150,015 positions, 117 by 117 weights, **109,512 bytes**, learned in **1.18 s**.
- the eval with the row shifted and divided once: **4.8503 bits a character**, 2.6913 a byte, top-1 **10,048 of 55,483**,
  **231,513 positions a second**.
- the same under the model's own softmax: 18.3120 bits a character, 10.1609 a byte, the same top-1, 159,463 positions a second.
- the wide matrix without the attention, entry 104: 4.9912 bits a character, top-1 the same, 219,024 bytes, 113,023 positions a
  second.
- the counts at the same depth: **2.7173 bits a character**, top-1 **27,038 of 55,483**, 1,735,628 positions a second.
**What the attention bought.** 0.1409 of a bit a character (4.9912 to 4.8503), the same top-1, half the weights and twice the
speed. What it did not buy: the counts are still **2.13 bits a character** ahead and pick the true symbol 2.69 times as often.
**The verdict, plainly.** The counts win at this depth on this corpus. The second path ranks now - 10,048 top-1 against the
counts' 27,038 - and its price is a kernel over points where the counts' is a count of what actually followed the same context.
Every path stays behind its switch; the default is the counts; and the experiments of this shape stop here.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run 4.1711 / 3.3911 / 2.8501
/ 2.7173, and `learn` in both readings above.

### 106. The second path is the run's default, and the counts are behind COUNT=1
Rule: the owner's final decision - the shared path, attention with the 117 by 117 matrix and the softmax, is the default of the
run, and the counts sit behind `COUNT=1`.
**What was built.** The run with no argument is the second path: it learns the weights from the corpus, prints the matrix and the
price, and that is the default. `COUNT=1` runs the counts' four depths. `talk` and `agent` speak from the second path unless
`COUNT=1`, and print which path they are on. Every path stays in the tree behind its own switch.
**The numbers**, the same corpus and eval as entries 104 and 105.
- the default run: 13,150,015 positions, 117 by 117 weights, **109,512 bytes**, learned in 1.24 s, **18.3120 bits a
  character** under the model's own softmax, 10.1609 a byte, top-1 10,048 of 55,483, 159,299 positions a second.
- the same weights with the row divided once and no exponential: **4.8503 bits a character**, top-1 the same.
- `COUNT=1`: 4.1711 / 3.3911 / 2.8501 / **2.7173** bits a character at depths one to four, unchanged.
**What it says on the three requests.** `talk` on `وقال إن` at SAY=80 says eighty spaces. `agent` on `اقرأ
/tmp/corpus/w100k24.txt` at SAY=60 says sixty spaces, after the rule read 100,002 bytes and kept 2,000 characters. `agent` on
`شغّل ls /tmp/corpus` at SAY=40 says forty spaces. The row's highest is the space at every step, so the speaker repeats it: the
second path ranks the eval better than chance - 10,048 top-1 - and its argmax is still the commonest symbol of the alphabet.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run as above, `COUNT=1` with
the four DEPTH lines, and the three requests in both paths.

### 107. The speaker says something when the last symbol is not in the alphabet, and the counts' keys say they need COUNT=1
Rule: two fixes the owner named. The speaker stopped and returned nothing when the last symbol of the request was outside the
alphabet - a Latin word, or the newline an `echo` leaves - and it is to fall back to the symbol's share instead of stopping. And
the old keys, which the second path does not read, must either keep working or say plainly that they need `COUNT=1`.
**What was built.** The attention state skips the positions the alphabet does not hold, and when none of them is held it falls
back to the alphabet's own share, the mean of its points - so the speaker always has a state and always says something. And a run
that is given a key of the counts path without `COUNT=1` prints one line naming those keys and saying to set `COUNT=1`.
**The numbers and the words.**
- the default run still reads **18.3120 bits a character**, 10.1609 a byte, top-1 10,048 of 55,483, 109,512 bytes of weights.
- `COUNT=1` still reads **4.1711 / 3.3911 / 2.8501 / 2.7173** bits a character at depths one to four.
- `وقال إن` with no newline at SAY=30: thirty spaces. `وقال إن hello` at SAY=30: thirty spaces. `echo 'وقال إن'` at SAY=30, with
  the newline in the request: thirty spaces. `اقرأ /tmp/corpus/w100k24.txt` at SAY=30: thirty spaces. Nothing comes back empty.
- `ORDER=4` without `COUNT`: `WARNING|ORDER is a key of the counts path and this run is the second path|set COUNT=1 to use it`.
  Two keys: `WARNING|ORDER MEMORY are keys of the counts path and this run is the second path|set COUNT=1 to use them`.
- with `COUNT=1` no warning is printed, and the counts read what they read.
**What it still is.** The speaker's highest is the space at every step, so what comes back is spaces and not words: the fix is
that it answers at all, not that it answers well.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, three tests, the default run, `COUNT=1`, the four
requests above, and the warning with one key and with two.
### 108. The counts path is gone, and the shared path is the only one
Rule: the owner's decision - remove everything of the counts path from the tree: `COUNT`, the table and the counts, the tiers and
the memory on disk, the discount, the depth, the merge, the escape, the window and every key they read. The shared path -
attention, the matrix and the softmax - is the only one, and the log and the history stay as they are.
**What was removed.** The packed table and its reader, the counts' depth and its laws, the two tiers and their inequality, the
memory on disk with its packing and its clock, the discount, the merge, the escape, the window and the price of a day, the stream
and the bench and the point and the tally and the symbol table, and the keys they read: `COUNT`, `DEPTHS`, `TABLE`, `DISCOUNT`,
`IN_SAMPLE`, `MERGE`, `SHIFT`, `W`, `ATT`, `K`, `ORDER`, `MEMORY`, `NOW`, `CHARACTERS_A_DAY`, `WINDOW`, `STREAM`.
**What stays.** The encoder and the point of a symbol, the attention over the context, the alphabet by the alphabet learned by the
outer product, the softmax built by squaring, the run's numbers, `talk` and `agent`, the log and the history.
**The size.** The file went from 4,301 lines to **731**: **3,570 lines removed**.
**The numbers.** The default run: 13,150,015 positions, 117 by 117 weights, **109,512 bytes**, learned in **1.19 s**, **18.3120
bits a character**, 10.1609 a byte, top-1 **10,048 of 55,483**, 157,432 positions a second.
**The words.** `وقال إن` at SAY=40: forty spaces. `وقال إن hello` at SAY=40: forty spaces. `اقرأ /tmp/corpus/w100k24.txt` at
SAY=40, after the rule read 100,002 bytes and kept 2,000 characters: forty spaces. `شغّل ls /tmp/corpus` at SAY=40, after 175
bytes came back: forty spaces.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines ok, the default run and the four
requests above; `COUNT=1` now changes nothing, because there is no counts path left to switch to.

### 109. The rank three tensor, and its weights are points of the ring
Rule: the owner asked for a tensor rather than a matrix - `W[i][j][k]`, learned by the triple product `x_i · x_j · y_k`, the
prediction summed over `i` and `j` for every `k`, the row normalized once - and then for the weights to be points of the ring and
every product a ring product, with the score taken from the representation itself.
**What was built.** `W` is the alphabet cubed, every weight a point of `ℤ[ω]`, so two numbers a weight. `x` is the difference of a
symbol's point from the state, which is a point too; the learning adds the ring product `x_i · x_j` to the point the symbol that
came holds; and the score of a symbol is the ring's own inner product of that product against its weight, `a·conj(b)`, summed
over `i` and `j`. `MATRIX=1` keeps the matrix the path grew from.
**The numbers**, `slice24` (sha `e5059a34...`, 23,900,000 bytes, 117 symbols) and `w100k24` (sha `ed769325...`, 55,488
characters), four symbols of context, learned from the first 1,000,000 characters because the whole corpus takes longer than the
measurement window:
- 1,000,000 characters learned in **17.07 s**; the weights are **117 by 117 by 117**, **25,625,808 bytes**.
- the eval: **18.0645 bits a character**, 10.0236 a byte, top-1 **10,048 of 55,483**, **889 positions a second**.
- the matrix of entry 106 on the whole corpus: 18.3120 bits a character, top-1 the same 10,048, 109,512 bytes, 157,432 positions
  a second.
- the counts, removed in entry 108: 2.7173 bits a character, top-1 27,038.
**What the tensor bought.** 0.2475 of a bit a character over the matrix, with the same top-1 - and it costs 234 times the weights
and a hundred and seventy seven times the time of a position. Learning the whole corpus at this rate would be about four
minutes.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, the run above, and the same run
with `MATRIX=1` for the matrix.

### 110. The dual numbers, the derivative, and the rotation that turned every weight into the same weight
Rule: the owner answered the question of the sum with the derivative. The dual numbers go on the path - every weight a point with a
part whose square is zero - and the derivative of the loss against a weight comes with the product itself. The update is a
rotation: the weight is multiplied by `ω` or by `ω²` and never added to, and the sign of the derivative picks the direction.
**What was built.** A dual number over the ring with `ε² = 0`; the product of two duals carries the derivative in its part; and in
the tensor's learning the weight of the symbol that came is turned by a third of a turn, by `ω` when the derivative is negative
and by `ω²` when it is positive.
**The numbers**, `slice24` (sha `e5059a34...`), `w100k24` (sha `ed769325...`), four symbols of context, the first 1,000,000
characters learned in 9.43 s:
- **6.8704 bits a character**, 3.8122 a byte, top-1 **1,390 of 55,483**, 25,625,808 bytes, 2,036 positions a second.
- the same tensor with the additive update of entry 109: 18.0645 bits a character, top-1 10,048.
**What the number is.** `log2(117)` is **6.8704**. The price did not fall to the uniform price by learning: every weight turned by
the same third of a turn at every position, so all the weights of the tensor became the same number, every symbol got the same
score, and the row became uniform. Top-1 fell from 10,048 to 1,390 for the same reason - the ties are broken by index, and 1,390
is what a uniform row gets by luck.
**What that says about the rule.** A rotation by `ω` is a third of a turn and the ring holds no smaller one: the weights have three
places to be and no way to be a little more of what they are. An update that can only turn cannot say how much, and the sum the
owner removed was the thing that made a weight the accumulation of what it had seen.
**The places that still add or subtract.** 42 in the new path, counting every `+` or `-` on a number of the model and not
counting array indices: the ring's product itself (3), which is defined by additions and subtractions (`a·c - b·d`,
`a·d + b·c - b·d`); the dual product (2); the closeness `a² - a·b + b²` (4); the attention's weighted sum (8); the learning's
body (13); the score's sum over `i` and `j` (6); and the pricing, softmax and plain (6). Inside the update itself there is
exactly one: the derivative read at `product.part.0 * weight.0 + product.part.1 * weight.1`. None of the other 41 is an update;
every one of them is how the ring multiplies or how a sum of contributions is read.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, and the run above.

### 111. The weight is a counter of Law 1: a turn, a carry, and the number the counter reads
Rule: the owner - the tuple is there, so the weight is a tuple. Every weight is a counter of Law 1, a tuple of ternary digits;
the update is a turn of the lowest digit, and the carry goes up when the digit has turned a whole turn; the magnitude the weight
reads is the counter's number; nothing is added to a weight, only turned and carried.
**What was built.** `DIGITS` ternary digits a weight, `turn_up` and `turn_down` for the two ways a digit turns, `counter_number`
for the number the counter reads, and the tensor is `117³` counters of fifteen digits. The learning's derivative picks the way:
a negative derivative turns the weight up, a positive one turns it down, and the count is never added to. The price reads the
number once, `product.value.0 · count`, and the ω part of the product is not read because a count sits on the ring's real axis.
**The digits, and why fifteen.** Law 1's inequality is `3^(k-1) - 1 < N <= 3^k - 1` with `N` the most turns one weight can
take, and a weight can be turned at most once a position: `N = 13,150,015`. So `3^14 - 1 = 4,782,968 < 13,150,015 <=
3^15 - 1 = 14,348,906`, and **fifteen digits** are the least that hold it - the same count entry 79 found for the corpus, from
the same inequality. The tensor is `1,602,213 · 15 = 24,024,195` bytes of digits.
**The numbers**, `slice24` (sha `e5059a34…`), `w100k24` (sha `ed769325…`), four symbols of context, the first 1,000,000
characters learned in 24.49 s:
- **16.2092 bits a character**, 8.9942 a byte, top-1 **92 of 55,483**, 24,024,195 bytes, 2,516 positions a second.
- the counters: **6,902,972,388 turns**, largest count **148,494**, **1,413,087 weights at zero** of 1,602,213, **0 turns past
  the top**, and **4,752,914,737 turns refused at zero**.
**Against the two numbers the owner asked about.** The rotation alone (entry 110) read 6.8704 and the addition (entry 109)
18.0645, so the counter is **9.3388 worse than the rotation and 1.8553 better than the addition**. But 6.8704 is `log2(117)`,
the uniform price, so it was never a learned number: **the counter is the first update on this path whose number is not a
collapse** - it is a bad model, not a broken one.
**What the run says, and what it costs.** Two thirds of the turns (4,752,914,737 of 6,902,972,388) are refused at zero, and
88 per cent of the weights never leave zero, because a weight whose derivative points down at zero has nowhere to go. The price
is carried by the few weights that do count, and top-1 falls to 92, below the uniform row's 1,390: the model is confidently
wrong, which is what a count with no count below it does.
**Three choices the owner may overrule.** (a) A turn below zero is refused rather than wrapping to the top, because a count of
turns has no count below it; a wrapping counter would instead send a fresh weight to 14,348,906. (b) The weight reads on the
real axis, so the price drops the product's ω part. (c) Fifteen digits is the corpus's bound; at `TRAIN=1000000` the largest
count was 148,494 and nothing wrapped.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, the two counter tests (`3^15 - 1`
turns read back as `3^15 - 1`, the turn past the top comes back to zero, three turns of a digit carry into the one above), and
the run above.

### 112. The counter goes, and the weight is a number learned by ordinary gradient
Rule: the owner's final decision - the counter goes and every tool of arithmetic is allowed. The weight is a number, learned by
an ordinary gradient: the derivative through the dual numbers, the step by subtraction, and the row normalised by the softmax.
**What was built.** Law 1's counter, its fifteen digits, the direction and the turns all go. The tensor is `117 · 6,885 =
807,651` numbers, laid a pair of the context first and the symbol being predicted after it, so a position walks the tensor once
and every row over the alphabet is contiguous. A position does five things: the pair's products (the dual's value, with the
part carrying the derivative against the first held point), the scores (each pair's row read over the alphabet and the sum
divided by the number of pairs, 6,885), the softmax in `f64`, the derivative of the loss against each score (`chance - 1` at the
symbol that came), and the step, `w -= rate · (chance - 1) · twice · product / 6,885`, at `RATE = 0.001`, which the environment
can override and which the run prints.
**The numbers**, `slice24` (sha `e5059a34…`), `w100k24` (sha `ed769325…`), four symbols of context, `RATE=0.001`, the first
**300,000** characters learned in 88.43 s:
- **6.4400 bits a character**, 3.5734 a byte, top-1 **9,392 of 55,483**, 6,461,208 bytes, 6,707 positions a second.
- the largest weight **0.0410**, and **807,651 weights moved off zero** - every weight of the tensor.
**It learns with the slice, which the two updates before it did not.** The same code at three slices, all printed:
20,000 characters **8.4897** bits a character and top-1 9,892; 100,000 **7.3532** and 10,048; 300,000 **6.4400** and 9,392. The
price falls as the corpus grows, which is what a gradient does and what neither the addition nor the counter did.
**Against the numbers the owner named.** The addition (entry 109) read 18.0645, so this is **11.6245 better**; the counter that
stops (entry 111) read 16.2092, so **9.7692 better**; the counter of Law 1 that was removed read **2.7173**, so this is
**3.7227 worse**. Top-1 is 9,392 against the matrix's 10,048.
**The cost, and why the slice is 300,000.** The learning is `0.29 ms` a position (88.43 s over 300,000), because every position
touches all 807,651 weights twice, once to read the score and once to step. A million positions is about 290 s of arithmetic
from that rate, and a single run here is held to about two minutes, so the number above is the three-hundred-thousandth
character and not the millionth. The slice is printed by the run, and the price is a price for that slice.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, the representation test, and the
runs above.

### 113. A state that stops and carries on, the curve to a million, and a weight in sixteen bits
Rule: the owner - a saved state and a resume, so the million positions can be reached over several runs; then the curve at
300,000, 600,000 and 1,000,000 characters with bits a character and top-1 at each point; then the size of the checkpoint on
disk.
**What was built.** `SAVE` writes the weights as little-endian `f64` behind a header of the positions learned, the rate and the
length; `LOAD` reads them back and the run carries on from that position. Both sides print the **sha256 of the weight bytes**,
so what was saved can be compared with what was loaded, byte for byte. `QUANT=n` keeps every weight in `n` bits - the sign, the
exponent and the highest bits of the mantissa, the rest rounded away - and prints the size that width takes.
**The proof that the state is the state.** Three links, each a save and the resume that followed it, printed by the runs:
`6cf3cd73…` saved at 299,996 positions and read back at the start of the next run; `52b4627c…` saved at 599,996 and read back;
`2edbd26e…` saved at 799,996 and read back. Every one of the three matched.
**The curve**, `slice24` (sha `e5059a34…`), `w100k24` (sha `ed769325…`), four symbols of context, `RATE=0.001`, one run a
chunk, each chunk carrying the state in and out:
| characters | bits a character | bits a byte | top-1 | positions a second |
| 300,000 | **6.4400** | 3.5734 | **9,392** | 6,666 |
| 600,000 | **8.9741** | 4.9795 | **2,071** | 6,682 |
| 800,000 | **7.9024** | 4.3849 | **6,837** | 6,737 |
| 1,000,000 | **7.7510** | 4.3009 | **2,234** | 6,661 |
**The curve is not monotone, and that is the finding.** The best point is the first one, 300,000 characters at 6.4400; the worst
is 600,000 at 8.9741; the million settles at 7.7510. More of the training slice makes the price on the eval **worse**, and the
top-1 moves with it, 9,392 down to 2,071. The slice is the corpus's first million characters and the eval is a different text,
so what the extra positions buy is fit to the training slice and not knowledge of the eval - the weights grow (largest weight
0.0410 at 300,000, 0.0379 at the million) and the price on the eval does not follow them down.
**The checkpoint on disk.** 6,461,236 bytes: 6,461,208 of weights, 807,651 of them at **64 bits** each, and 28 of header.
**A weight in sixteen bits, and what it costs.** At the million-position checkpoint, the same weights rounded before the price:
32 bits and 24 bits both read **7.7510**, the same number to four places, at 3,230,604 and 2,422,953 bytes; 16 bits reads
**7.7552**, **0.0042 worse**, at 1,615,302 bytes. So the tensor keeps its price in a quarter of the disk, and the last bit of the
mantissa is the only thing the quarter costs.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, and the runs above, each printing
its own slice, settings and fingerprint.

### 114. The price was 6,885 times sharper than the score the weights were learned against
Rule: the owner - before any change to the way the model learns, find out which of two branches we are in: memorising the slice,
or a learning step that spoils itself. Three prices at every point, in one run: the positions the gradient was taken on, a
holdout of the same slice that the learning never saw, and the eval. And the shape of the weights at every point.
**A disagreement found on the way, and fixed.** The learning divided every score by the number of pairs, 6,885, and the price
did not. So the weights were learned to produce one distribution and the price read a distribution **6,885 times sharper** - a
row far more confident than the one the gradient ever saw, which is what a confidently wrong model looks like from outside. The
price now divides by the same 6,885, and the eval and the two slice prices are one function, `price`, so they cannot drift apart
again.
**What the factor did to the number, measured, and what it did not.** The softmax price divides the row by its own width -
`(score - top) / ((top - low) / 32)` - so a factor applied to every score cancels inside it, and the only places the missing
division could show are the `max(1.0)` on that width and the plain row, which adds one to a score instead of dividing by a width.
Measured on the `arabic_clean` pair (38 symbols, 13,585 eval positions, `RATE=0.001`), the softmax reading is **identical before
and after the repair**: 11.1454 at 20,000 characters, 12.3606 at 100,000, 11.4763 at 300,000 and 11.5512 over the whole corpus,
on both trees. The plain row moves, and by little: 4.7898 / 4.7831 / 4.8676 / 4.7919 before, 4.8685 / 4.8519 / 4.9267 / 4.8588
after - between 0.067 and 0.079 of a bit a character worse. So the price and the learning do agree now, which is worth having, but
**no number this log reports through the softmax moved with it**, and the shape of the curve is not an artefact of the
disagreement: it is the same before and after, on both readings, with the first point the best one. "6,885 times sharper" is the
scale of the score, not the scale of the distribution the softmax reads; the plain row is where a factor of that size is felt at
all, and even there it is worth less than a tenth of a bit.
**What was built.** `DEPTH` names the context, `HOLD=n` keeps the last `n` characters of the slice out of the learning, `SAMPLE=n`
prices every `n`th position of a range, and the shape of the weights is printed as largest, mean square, and how many are over
one.
**The first row**, `slice24` (sha `e5059a34…`), depth 4, `RATE=0.001`, a slice of **100,000** characters of which **49,996** were
learned and **50,000** held out, every 50th position priced:
- **trained 7.3459 bits a character**, top-1 157 of 1,000; **holdout 7.1686**, top-1 180 of 1,000; **eval 7.4559** (`w100k24`,
  sha `ed769325…`), top-1 9,818 of 55,483.
- largest weight **0.0339**, mean square **0.000005**, **0** weights over one, 807,651 moved off zero, 6,461,208 bytes.
**What the row says.** The held-out positions are **better** than the trained ones, by 0.1773 bits a character, so at this point
there is no memorisation of the training positions: the start of the slice is simply harder than its end. The eval is 0.2873
worse than the holdout, which is the distance between two texts, not between seen and unseen. The mean square says the weights
are nowhere near one, so nothing in the step is diverging either - the branch is neither of the two the owner named yet, and the
four-point table is what will tell.
**The rest of the curve is not in this entry.** The points at 300,000, 600,000, 800,000 and 1,000,000 characters need between
200,000 and 900,000 positions of learning each, and the machine is running this at 0.9 ms a position against 0.29 ms earlier in
the day, so each point is two runs carrying the saved state. The table follows in the next entry, with the same slice, the same
holdout size and the same settings.
**The saved state is an input, so it is refused and not trusted.** The reader no longer panics on a file it cannot use: a state
that is missing, short, or not this model's header is refused with the file and the reason, and the run leaves by **exit code
two**. Three refusals checked on the built binary: a file whose header promises three weights and has five bytes after it
(`/tmp/bad.bin: 3 weights want 24 bytes and the file has 5 after the header`), a file that is not there (`No such file or
directory`), and a file whose header is not this model's (the file said `"HELLO"` and the reader wanted its own four-field header). All three exit 2.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the three test lines, the three refusals, and the run
above.

### 115. The probe that asks the price whether it is a distribution, and the first barrier
Rule: the owner - a price can only be called a measure of knowledge if it is a probability distribution, and a number can only
be called an improvement if it is below the uniform price. Both are to be printed by the run and neither is to be taken on
trust.
**What was built.** `PROBE=1` prices the eval and, at each of the first twenty positions it measures, sums `2^-cost` over the
whole alphabet; the line prints the least and the most of those twenty sums, the price in bits a character, and `log2(alphabet)`
beside them, so the uniform price is never out of sight of the number. It runs on both paths - the tensor and `MATRIX=1` - and
it prints once, on the eval, whatever else the run is doing.
**The units, corrected.** The check is `Σ 2^-cost`, not `Σ exp(-cost)`: the price is `log2(total / raised)`, so `2^-cost` is
`raised / total` and the sum is one by construction. In natural exponentials the sum would not be one and nothing would be wrong.
**What the probe says on the arabic_clean pair** (38 symbols, 13,585 eval positions, `RATE=0.001`, `log2(38) = 5.2479`):
- the tensor: the twenty sums run from **1.000000000000** to **1.000000000000**, and the price is **11.5512** bits a character.
- `MATRIX=1`: the twenty sums are **1.000000000000** on both ends, and the price is **19.6351**.
- the same rows priced by an exact softmax of the scores, with no truncation of the exponent and no fixed point, read **11.6067**
  bits a character on the eval - so the rounding is not what lifts the number, and the price is a distribution that is simply
  worse than uniform.
**The first barrier.** A price below `log2(alphabet)` is the first thing a learned model has to do; above it, the model is worse
than guessing evenly and no amount of it is knowledge. The barrier is **5.2479** on 38 symbols and **6.8704** on 117. The tensor
stands at 11.5512 on this pair and the lane's at 7.3459, both above their barrier, so nothing on this path has yet learned
anything above the uniform guess - the numbers above the barrier are a loss being measured, not learning.
**The counter line, fixed.** Every measurement carries one line:
`COUNTER|alphabet A|free variables N|named constants M|env knobs E|steps S|positions n|bits per char B|log2(A) L|knowledge K|knowledge per 1000 variables X`,
with `K = (L - B) * n` and `X = K / (N / 1000)`, higher `X` better, and `n` the positions `B` was measured on and no other - a
rate measured on the eval and multiplied by the corpus's positions would be a mixing of units and is not reported. `A` has to be
the same on both sides of any comparison. On this pair: `alphabet 38|free variables 28158|named constants 7|env knobs 14|steps
392614|positions 13585|bits per char 11.5512|log2(38) 5.2479|knowledge -85630|knowledge per 1000 variables -3041`.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the one test, and the probe on both paths, with a
checkpoint, and with a holdout - one line each, and no line when `PROBE` is unset.

### 116. One exponential: the price is the distribution the weights were trained against
Rule: the synthetic corpora said the price was not a probability. A row divided by its own total cannot read 5.9872 bits a
character on ten symbols where `log2(10) = 3.3219`, and it cannot read 1.2145 on two symbols where `log2(2) = 1.0000` while the
probe says the row sums to one. Both happened, so the price and the learning were not the same distribution.
**What was wrong.** The price fed its exponent in units of a thirty-second of the score's spread, and the fixed-point exponential
read that argument in units of `1/1024`. The exponent never left `[-32, 0]`, so the row came out nearly flat whatever the scores
were. The learning, on the same scores, used a true `f64` softmax. Two temperatures: one for the weights, one for the price.
**What was built.** The price uses the learning's exponential - `(score - top).exp()`, the same function on the same scores at the
same temperature - and the row is divided by its own total. The fixed-point exponential and its scale go with it, so the model
holds one exponential and not two, and the probe reads the same row the price does.
**Before and after**, the same four files, the same commands, the same probe, on `334b683` and on `334b683` with this change and
nothing else:
| corpus | A | log2(A) | before | after |
| `abab…` | 2 | 1.0000 | 1.0000 | 1.0000 |
| `abcd…` | 4 | 2.0000 | 2.0000 | 2.0000 |
| random over ten symbols | 10 | 3.3219 | 5.9872 | **3.3262** |
| skewed over two symbols | 2 | 1.0000 | 1.2145 | **0.6036** |
The probe prints `least 1.000000000000|most 1.000000000000` on all four, before and after: the row was always a distribution, and
what was wrong was that it was the wrong distribution. With the price on the learning's exponential, the random corpus sits at
3.3262 against `log2(10) = 3.3219` and the skewed one at 0.6036, below its uniform price.
**What is still wrong, and it is not the price.** `abab…` reads exactly `log2(2)` and `abcd…` exactly `log2(4)` after the
learning, on corpora whose next symbol is fixed by the one before it. The weights of those two tensors stay at about `1e-5`, so
the update is not moving them, and the price cannot read a signal that was never written. Finding that is the next entry; this
one does not touch the update.
**What this does to every number before it.** Nothing in this log before this entry is comparable with anything after it: the
row it was measured against was nearly flat, so the prices were the price of a flat row and not of the model's own. On the
`arabic_clean` pair the same run reads **11.5512** before and **4.5175** after, and the matrix **19.6351** before and **4.2489**
after - a factor of two and a half and of four and a half on the same weights. The numbers are not wrong; they are numbers about
a different distribution.
**The counter line**, on the `arabic_clean` pair (38 symbols, 13,585 eval positions, `RATE=0.001`, `n` the positions the rate was
measured on):
`COUNTER|alphabet 38|free variables 28158|named constants 6|env knobs 15|steps 392614|positions 13585|bits per char 4.5175|log2(38)
5.2479|knowledge 9923|knowledge per 1000 variables 352`
and the matrix: `COUNTER|alphabet 38|free variables 1444|named constants 6|env knobs 15|steps 392614|positions 13585|bits per char
4.2489|log2(38) 5.2479|knowledge 13572|knowledge per 1000 variables 9399`. Both are **below** the uniform price for the first time
on this corpus, which is what the barrier in entry 115 was for.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, the one test, the eight runs above, and the four
synthetic files again with the probe on the built binary: `abab` 1.0000, `abcd` 2.0000, random over ten **3.3262**, skewed
**0.6036**, every one of them with `least 1.000000000000|most 1.000000000000`.

### 117. The turn that was never in the path, and the shape that carries the order

The four shapes below were built and measured, one at a time, and only the last one is in the tree.
**The bug first.** A turn by a power of `ω` on the position of the context existed in `attention_state`, and the path the
measurements run through - `learn`'s own `attend` closure - never called it: it summed the raw points. So every price in
entries 112 to 116 was a price on a context whose order had been thrown away before the score. The two contexts `abab` and
`baba` gave the same number, and that is why `abab…` sat exactly at `log2(2)` and `abcd…` exactly at `log2(4)`.
**The turn, moved into the path.** The position `k` before the one being read is turned by `(-ω)^k`. `-ω` is a unit of `ℤ[ω]`,
so the turn is a rotation and never a change of size, and its order is six, so the first six positions of a context are told
apart. A turn by `ω` alone has order three and gives the first and the fourth position the same unit, which is exactly the pair
a context of four cannot tell apart; with `ω` the four-symbol corpus read **5.1918**, worse than its own uniform price.
**The score reads the ring the learning wrote.** The learning's product used both parts of the ring product and the score used
only the real part, so the price was taken on a number the weights were never moved by. Both now call `ring_product` and both
read `.0 + .1`.
**The four shapes that were measured and removed**, at the law's depth on the four synthetic files:
| shape | `abab` | `abcd` | random over ten | skewed over two |
| pairs of symbols, no turn (main) | 1.0000 | 2.0000 | 3.3262 | 0.6036 |
| pairs, turn by `ω^k` | 0.4225 | 5.1918 | 3.3498 | 0.5935 |
| position × symbol rows | 0.1831 | 2.4489 | 3.8946 | 0.8521 |
| position × symbol, row normalised to its own spread | 0.1831 | 2.7573 | 3.9884 | 0.8521 |
| `ℤ[i]`, turn by `i^k` | 1.0000 | 2.8780 | 3.3397 | 0.5804 |
| symbols spread on the lattice by rings | 0.1831 | 2.7573 | 3.9884 | 0.8521 |
| **pairs, turn by `(-ω)^k` (kept)** | **0.8383** | **1.9248** | 3.3487 | 0.5595 |
Only the last one puts `abab` under 1 and `abcd` under 2 at the same time, which is the condition the shapes were judged by.
**The numbers, whole corpus, default depth four, `RATE=0.001`:**
`COUNTER|alphabet 2|free variables 6|named constants 6|env knobs 14|steps 19996|positions 4996|bits per char 0.8383|log2(2) 1.0000|knowledge 808|knowledge per 1000 variables 134611.7948`
`COUNTER|alphabet 4|free variables 40|named constants 6|env knobs 14|steps 19996|positions 4996|bits per char 1.9248|log2(4) 2.0000|knowledge 376|knowledge per 1000 variables 9391.6609`
`COUNTER|alphabet 10|free variables 550|named constants 6|env knobs 14|steps 19996|positions 9996|bits per char 3.3487|log2(10) 3.3219|knowledge -267|knowledge per 1000 variables -485.8689`
`COUNTER|alphabet 2|free variables 6|named constants 6|env knobs 14|steps 19996|positions 9996|bits per char 0.5595|log2(2) 1.0000|knowledge 4404|knowledge per 1000 variables 733927.3259`
**The four-symbol corpus moves the right way with more training**, which the flat shapes did not: 1.9856 at 1,000 positions,
1.9598 at 5,000, 1.9248 at 20,000.
**The Arabic slice**, `slice24` sha `e5059a34…b694`, eval `w100k24` sha `ed769325…0bee`, `TRAIN=5000`, `SAMPLE=200`:
`COUNTER|alphabet 117|free variables 807651|named constants 6|env knobs 9|steps 1|bits per char 5.6151|knowledge per 1000 variables 86.2357`,
top-1 9,867 of 55,483. The 20,000 and 200,000 position runs do not fit in one run at this size - 807,651 weights at about a
thousand positions a second, the lane's `SPEED` line reads 1,082 on one thread - and are the next entry's job, in chunks
through `SAVE` and `LOAD`.
**The counter line, put back to its ten fields.** The line the lane's build printed had lost `positions`, `log2(A)` and
`knowledge`, reported `steps` as the constant `1`, and counted nine knobs where the binary reads fifteen environment keys.
The four lines above are what the binary prints now: `steps` is the positions the learning moved weights at, `env knobs` is
the fifteen `var` reads less `RATE`, which is counted with the claims, and `knowledge` is `(log2(A) - bits) * positions`.
The prices did not move with the line: `abab` 0.8383, `abcd` 1.9248, `r10` 3.3487, `skew` 0.5595, and `abcd` 1.9856 at
1,000 positions and 1.9598 at 5,000.
**What the turn costs on text whose next symbol is not fixed.** The same command as entry 116 on the `arabic_clean` pair
(38 symbols, 13,585 eval positions, whole corpus, `RATE=0.001`) reads **4.8119** against **4.5175** on `9f04409`, and
`MATRIX=1` reads **4.2489**, unchanged because that path never calls the attention. A random 117-symbol corpus of 20,000
characters reads 5.6921 on `9f04409` and **5.9916** with the turn. So the turn buys `abab` 0.1617 bits and `abcd` 0.0752,
and costs 0.2944 on the Arabic pair and 0.2995 on the random 117-symbol one.
`COUNTER|alphabet 38|free variables 28158|named constants 6|env knobs 14|steps 392614|positions 13585|bits per char 4.8119|log2(38) 5.2479|knowledge 5924|knowledge per 1000 variables 210.3835`
**The speed, by the weight and on one thread.** The same shape - 117 symbols, depth four, 807,651 weights, every one of
them off zero - learns 19,996 positions in 17.24 s on `9f04409` and 18.10 s with the turn: 1,160 and 1,105 positions a
second. A position walks the whole tensor twice, once for the scores and once for the step, so those are 1.87 and 1.78
thousand million weight visits a second, one thread and no vector instructions. The lane's `SPEED` line on its Arabic slice
reads 1,082 positions a second and 3,286,296 operations a position on the same 807,651 weights, which is this shape's speed
and not a slower machine. The matrix's step touches one row of 117 weights a position where the tensor's touches 1,615,302,
so the matrix is faster a position by the work it does not do, and a ratio between the two is a ratio of two shapes.
**Still open, and not fixed here.** `r10` reads 3.3487 against `log2(10) = 3.3219` at every shape measured, including the flat
one it started from (3.3262): a row that is very slightly worse than the uniform row on a corpus with no order to learn.
**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, one test, the eight runs above, the four-symbol
corpus at 1,000, 5,000 and 20,000 positions, the Arabic pair on both paths, and the 117-symbol corpus before and after the
turn.

## 118 - the ranks' weights: the price backs off, and the weights are five numbers

**The shape.** `BACKOFF=n` prices a symbol by the mixture `p(s) = sum over r of lambda_r p_r(s)`, with `r` running over the
context ranks `1..n`. Each `p_r` is itself a whole distribution: a context the corpus never showed falls back inside it to
the rank below rather than to zero, so the mixture of distributions is a distribution and `lambda` sums to one. The counts
are the corpus's own and are not weights; the only variables are the `n` numbers of `lambda`, learned by gradient on
positions of the training file and renormalised after every step. `BYTES=1` counts the files' bytes instead of their
characters, so a price can be read on the same unit as a byte-level reference.

**The numbers, order five, five variables.** The Arabic pair (`slice24` 23,900,000 bytes into `w100k24` 100,000) reads
**2.1550 bits a byte** on 99,995 positions, against the byte-level reference's **2.1621**: the mixture is 0.0071 under it.
The weights are `0.0816, 0.0816, 0.2372, 0.2649, 0.3347`, and they rise with the rank, so the price trusts the longest
context most. On characters the same pair reads 2.7969 bits a symbol on 55,483 positions with weights
`0.0794, 0.0794, 0.2016, 0.2743, 0.3653`, which is 1.5519 bits a byte over the 1.8022 bytes a character.
`BACKOFF|order 5|weights 0.0816,0.0816,0.2372,0.2649,0.3347|train 1.8708 bits|eval 2.1550 bits per byte on 99995 positions|variables 5|seconds 1.152`
`SPEED|positions per second 86769|operations per position 10|threads 1`

**The measurement that was wrong all day, and is recorded here so nobody repeats it.** The gate's `abcd` eval file
(`abcd_eval-34668d71.txt`) is the **reverse** cycle: its first forty bytes are `dcbadcbadcba...` while the training file's
are `abcdabcdabcd...`. Every `abcd` price measured on it before this entry is therefore a price on transitions that appear
nowhere in the training, and every one of those numbers is void, including the four-shape table of entry 117. A forward
eval file, five thousand bytes of `abcd`, is `/downloads/abcd_fwd_eval.txt`, and on it this path reads **0.1663 bits** on
4,995 positions with weights `0.0725,0.0725,0.2850,0.2850,0.2850`. The same file on the two-layer shapes of this session
reads 4.4740/4.5515 at one column of sixteen cells and 0.7408/1.7241 at two columns of eight, so the mixture is an order of
magnitude ahead of them on the corpus that tests order.

**On `abab`.** 0.1932 bits on the training positions and 0.1933 on the eval's 4,995, weights
`0.1254,0.1254,0.2498,0.2498,0.2498`.

**Still open.** The layers are not on this path: this entry adds the reference, and the layers are to be built over the
mixture, not beside it. The Arabic reference of 2.1621 was measured with a byte-level count of the same two files.
**A symbol the training never showed costs 39.86 bits here**, because the first rank's fallback is zero and the mixture is
clamped at `1e-12`; the `arabic_clean` eval has no such symbol, so nothing in this entry's numbers carries it, and a corpus
whose eval holds an unseen byte or letter would read its price raised by about forty bits for each one.
**The counter line.** This path printed five fields with prose inside `free variables`; it prints the ten of entry 115 now,
with `steps` the gradient steps the five weights were moved by and `env knobs` the seventeen `var` reads less `RATE`. The
lines below are the `arabic_clean` pair this machine holds - the `slice24` figures above are the lane's run on a corpus that
is not here - and they keep the shape the entry was judged by:
`COUNTER|alphabet 256|free variables 5|named constants 6|env knobs 16|steps 60|positions 24586|bits per byte 1.9520|log2(256) 8.0000|knowledge 148696|knowledge per 1000 variables 29739161.0478`
`COUNTER|alphabet 38|free variables 5|named constants 6|env knobs 16|steps 60|positions 13584|bits per char 2.5727|log2(38) 5.2479|knowledge 36340|knowledge per 1000 variables 7268042.2823`
`COUNTER|alphabet 4|free variables 5|named constants 6|env knobs 16|steps 60|positions 4995|bits per char 0.1663|log2(4) 2.0000|knowledge 9159|knowledge per 1000 variables 1831883.1939`
`COUNTER|alphabet 2|free variables 5|named constants 6|env knobs 16|steps 60|positions 4995|bits per char 0.1933|log2(2) 1.0000|knowledge 4029|knowledge per 1000 variables 805890.0918`
The same `arabic_clean` pair reads 1.9520 bits a byte at order five and **2.4808** at order three, weights
`0.2096,0.2096,0.5808`, so the ranks are carrying the price and not the unigram alone. The rising weights of the lane's run
come out here too: `0.0839,0.0839,0.2037,0.2690,0.3595` on characters against the lane's
`0.0794,0.0794,0.2016,0.2743,0.3653`, and `0.0884,0.0884,0.2403,0.2628,0.3200` on bytes against
`0.0816,0.0816,0.2372,0.2649,0.3347`.

**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, `cargo test --release`, the Arabic pair on bytes
and on characters, `abcd` on the forward eval, `abab`, and the same pair at order three.

## 119 - the floor is regular: no symbol costs infinity

**The shape.** The unigram's price becomes `(count + smoothing) / (total + smoothing * alphabet)`, and a symbol the corpus
never showed reads the same formula with a count of zero instead of skipping the rank. The higher ranks keep their own
backoff, so a context that contains the unseen symbol falls to the rank below until the floor answers it. `SMOOTH` sets the
alpha and defaults to 0.5, which is the constant the unigram already carried, so the floor changes nothing on a file whose
symbols are all in the training alphabet. Every run of this path now prints `INIT`, the price with the weights flat at `1/order`
before any learning, so movement is read against where it started.

**The numbers, order five, five variables.** Arabic at the character level (`slice24` into `w100k24`, 55,483 positions):
**2.7969 bits a symbol before this entry and 2.7966 after**, weights unchanged at
`0.0794,0.0794,0.2016,0.2743,0.3653`, and `INIT` reads **3.1335**. At the byte level (`BYTES=1`, 99,995 positions) the
price is **2.1550 bits a byte** before and after, `INIT` reads **2.4737**, and the weights are
`0.0816,0.0816,0.2372,0.2649,0.3347` - the byte path has no unseen symbol at all, since every byte of 0..255 is a symbol
and the floor was already regular there.

**The file with symbols the training never showed.** `/downloads/arabic_unseen.txt` is `w100k24` with one character the
corpus does not contain (`Ω`, absent from the training alphabet) written every hundredth character: 555 of 55,483
positions. At the character level it read **3.2170** before this entry and **3.0645** after. The difference over the plain
file is 0.4201 bits a position before and 0.2679 after, spread over 555 positions, so one unseen symbol cost **42.0 bits**
before and costs **26.8 bits** now - the clamp at `1e-12`, which is 39.86 bits, replaced by the floor's own price of
`log2(23900000 / 0.5) = 25.5` bits plus the mixture's share. `INIT` on that file reads 3.3897.

**Still open.** The floor is regular but the alpha is a knob and not yet chosen by measurement; a larger alpha makes an
unseen symbol cheaper and a seen one dearer, and this entry does not sweep it. A symbol outside the training alphabet is not
counted in the denominator's own alphabet, so the rank's row sums to one over that alphabet and carries the floor outside it -
1.3e-6 of mass on this pair - which moves no printed digit, and is written here so that "the mixture is a distribution" is
read with its one exception.
**The counter line, on the pair this machine holds** - the `slice24` figures above are the lane's run, which this machine
cannot repeat. `SMOOTH` is the seventeenth key, so the knob count reads 17 from this entry and the lines of entry 118 read 16
because that was the count then:
`COUNTER|alphabet 38|free variables 5|named constants 6|env knobs 17|steps 60|positions 13584|bits per char 2.5727|log2(38) 5.2479|knowledge 36340|knowledge per 1000 variables 7268042.2823`
`COUNTER|alphabet 256|free variables 5|named constants 6|env knobs 17|steps 60|positions 24586|bits per byte 1.9520|log2(256) 8.0000|knowledge 148696|knowledge per 1000 variables 29739161.0478`
`COUNTER|alphabet 38|free variables 5|named constants 6|env knobs 17|steps 60|positions 13719|bits per char 2.7815|log2(38) 5.2479|knowledge 33837|knowledge per 1000 variables 6767332.9212`
**The floor costs nothing where there is no unseen symbol**, which is the check that the constant did not move: on
`arabic_clean` the plain pair reads **2.5727** on characters and **1.9520** on bytes before this entry and the same after,
with `INIT` at 2.8616 and 2.2434. The same pair with `Ω` every hundredth character (135 of 13,719 positions) reads **2.9811**
before and **2.7815** after. `abcd` on the forward eval still reads 0.1663, with `INIT` at 0.5146, so the learning moves that
row by 0.3483 bits and the floor did not touch it.
**`INIT` is printed on this path only.** The tensor path prints none, so "every run" in the paragraph above is every run of
`BACKOFF`.

**Checked.** Build, `cargo clippy --all-targets -- -D warnings` 0 errors, `cargo test --release`, and the four runs above:
plain and unseen files, each at the character level and at the byte level, on the binary before and after.

## 120 - the block: one tensor in three dimensions, the backoff as a loss, and five comparisons at one budget

**The shape.** `block` is a new command in the binary and `src/bin/block/mod.rs` its file. The parameters are one
tensor `T[c][i][j]` of `cells by width by width` and the block around it: an embedding, a positional encoding that is
the ring's turn written into the width and costs no weight, an attention whose score is the tensor's own slices, a
value projection, two feed-forward layers with a hyperbolic tangent between them, a residual and a normalisation at
each of the three, a head, and the cycle. The three modes read that one tensor: the **2D slice** is one cell,
`T[c][..][..]`, a matrix, and it is the determination mode; the **3D form** contracts the tensor with the window,
`y_i = (1/K) sum_k sum_j T[c_k][i][j] h[q-c_k]_j`, and it is the home mode; the **5D extension** composes the tensor
with itself, `F[i][j][c][l][c'] = T[c][i][j] T[c'][j][l]` with `j` summed, five indices and not one weight the tensor
did not already hold. A cycle is 3D, 2D, 5D and back to 3D, and repeating it is deeper thinking over the same weights,
so zero, one and three cycles carry the same 28,960 weights to the last one. Depth is ordinary deepening and not a
dimension: the fifth dimension is a wider relation on the same points, never a fourth axis of layers.

**The ceiling of the fifth dimension, from the covering law.** A neighbourhood of reach `r` and cell size `h` in `n`
dimensions holds `(2r/h + 1)^n` cells, so at a fixed reach the count grows as `rho^-n`: reach one is 9 cells in 2D, 27
in 3D and 243 in 5D, which is why the second dimension determines and the fifth searches relations. At a fixed weight
budget `B` a tensor of order `n` over `D` points costs `D^n`, so the points per axis are `B^(1/n)`: at the run's
`B = 16,384` that is **6.9** at order five and **5.0** at order six, and the ring's turn needs six values on the axis to
keep the six positions of a context apart. Order five is therefore the last one that still indexes the turn, and it is
the ceiling the run uses and not a preference.

**The loss.** The block's own cross-entropy plus the Kullback-Leibler divergence to the backoff mixture at a weight
that falls linearly to zero over the run. The mixture is the ranks and the floor of the price path, fitted the same
way, and it is a teacher here and not an initialisation: its own numbers are small, and a weight of zero would leave
the block with nothing to move. The derivative of the divergence against the logits is `p (ln p - ln q)` less the
row's own mean, so the two terms step through one softmax.

**The corpus, and the command that cuts it.** `labeed corpus` reads the pairs file and writes the two texts, `CUT`
pairs in a hundred to the learning and the rest to the price, each pair's two sides on their own line. The text is
Tatoeba English-Portuguese, `por.txt` sha `8f6ccaf1f12d26d8c36ebac3b606d05a79831fdf6ae87fced9bab77fa58e8563`,
28,836,971 bytes, **197,147 pairs**; at 90 in a hundred the learning text is 177,432 pairs, **10,556,329 bytes**, sha
`561399f986d3e77e45fdb356d16b0fe147b1d02c14b67225c6eaf8d0b0939828`, and the price text is 19,715 pairs, **2,224,430
bytes**, sha `5ad7ee6202e0cf0b1ca2e576bbfa097b3768169897d0a84ccdb18bf6d06f0244`. The Duolingo en_pt of the brief is not
on this network: the Harvard Dataverse DOI `10.7910/DVN/38OJR6` answers **403** from Akamai on every route tried
(`api/access/datafile`, `api/datasets`, `doi.org`, and the fetch tool), and the HuggingFace mirror of it is a loader
that points back at the same Dataverse. So the fallback the brief named is the corpus here and the Duolingo numbers
are not measured.

**The numbers, one budget, three seeds.** Every run: 40,000 positions of the learning text, `SAMPLE=100` over the
price text, **21,929 positions** priced, rate 0.01, `INIT` **6.8580** = `log2(116)` on every arm, 28,960 weights on
every arm. Zero cycles reads **4.5488, 4.4511, 4.5717** bits a symbol, mean **4.5239**; one cycle **4.5013, 4.4896,
4.3794**, mean **4.4568**; three cycles **4.4003, 4.4234, 4.4856**, mean **4.4364**. One tensor with three
neighbourhoods against three separate tensors, one cycle: the split arm reads **4.3454, 4.5557, 4.2561**, mean
**4.3857**. Ordinary attention against the tensor's own: ordinary reads **4.6882, 5.2923, 5.4654**, mean **5.1486**.
The divergence at `LAMBDA=0.5` falling to zero against no divergence at all: no divergence reads **4.6139, 4.2574,
4.2898**, mean **4.3870**.

**What the numbers say.** The cycle pays: one cycle is **0.067** bits better than none and three cycles **0.088**, and
the direction is the same in two of the three seeds at each step. The split tensor is **0.071** better than the shared
one. Ordinary attention loses by **0.690**, which is the only one of these gaps larger than the spread of the seeds
(0.02 to 0.12 bits on a single arm), so it is the one verdict this run settles. The divergence is **0.070** worse on
the mean at this length, which is inside that spread: it is built, it steps, and it has not earned its place yet on
40,000 positions.

**The cost, on one thread.** 1,262 to 1,298 positions a second with one cycle, 1,022 to 1,031 with three, 1,967 to
1,972 for the split arm, 2,082 to 2,089 for ordinary attention and 6,608 to 6,735 with no cycle; the price over the
21,929 positions takes 1.15 s with one cycle against 0.65 s with none. The tensor is alive and not a decoration: its
mean absolute weight is **0.0204** after one cycle's 40,000 positions against **0.0145** with none.

**Checked.** `cargo build --release`, `cargo clippy --all-targets -- -D warnings` 0 errors and no `#[allow(`, and
`cargo test --release`: three tests, one of them the gradient against the derivative by central differences on all
seven parameter groups at 1e-5, one of them the first price being the uniform price exactly, and `labeed corpus`
reproducing both shas above from `por.txt` byte for byte.

**Still open.** The Duolingo en_pt download; a longer run than 40,000 positions, since the arms are still moving at
the end of it; more seeds than three, because two of the five comparisons sit inside the spread; and the divergence's
weight, which this run does not choose.

**The cut, the clip, and two loops.** The backward pass now reads at most `KEPT` steps of the cycle (eight by
default), so a prediction's memory and work are bounded by that number and not by how many times the cycle is
repeated: a step further back than `KEPT` is a constant to that prediction and carries no gradient. The gradient's
whole norm is cut at `CLIP` (one by default) before the step. On seed 11 the clip never fired: one cycle with the cut
and the clip reads **4.5013**, the same number as without them, so the gradient's norm stayed under one on this text.
Two full loops read **4.2682** on the same seed against one loop's 4.5013 and three loops' 4.4003, which is the
direction the search on loops found: two is the arm to measure next, and one seed is not the measurement.

**Void, and why.** Every block number above this paragraph is void. The gradient the block was trained with was wrong in
three places: the residual `h = x + wo o` was never differentiated against `x`, the last row's gradient was written over
the cycle's own contribution instead of added to it, and the ordinary attention's query path was missing while its
projection was divided by the square root twice. The gradient check passed because the tiny network it used had a head
whose rows were equal, so the price was uniform whatever the weights did, the loss did not move, and the test compared
zero with zero. The test now prints the length of both gradients, treats a zero as a failure, and uses a network whose
head rows differ; on it the analytic gradient matches central differences to 6e-10 on every field, on both attention
arms, with the cycle off, and with each mode alone. The numbers are to be measured again on the corrected gradient.

**The fourth dimension.** The cycle is 3D, 2D, 4D, 5D and back to 3D. The fourth dimension is the tensor composed with
itself, `F[c][i][l][c'] = sum_j T[c][i][j] T[c'][j][l]`: four indices, the middle one summed, the second hop reading the
first hop's vector. The fifth keeps the middle index, `O[c][i][j][l][c'] = T[c][j][l] T[c'][i][j]`: five indices, the
middle one shared by the two appearances of the tensor and summed only where the state picks it out, so the fifth
dimension is the hop times the state read through a slice, and not one weight the tensor did not already hold.
`MODE=n` runs one mode alone, which is how each dimension's own contribution is read.

**No default path.** The binary carries no corpus path of its own: `CORPUS`, `EVAL`, `PAIRS`, `TRAIN_OUT` and `EVAL_OUT` are read and a run that names none leaves with exit code two and a line saying which one is missing, because a default under `/tmp` is a file that is gone the next day and a number measured on it cannot be reproduced from the tree.

**The seed was not a seed.** The block's initialisation put the seed into `w1` alone, and every other weight started at
zero or at one, so three seeds were three copies of one run: 4.7134 on all three. The seed now reaches `w1`, `w2`,
`wo`, `head`, `gain` and `t`, each from its own salt, and it does not touch `e` or `symbol_point`: the representation of
a symbol is the rule it was, and the seed is not in it. The head starts with every row equal to one vector drawn from the
seed, so the price before any training is still `log2(alphabet)` exactly while the trajectory is not: the rows separate
on the first step, where the derivative against a row differs by row, and from the second step the block below the head
carries a gradient too. The first line prints the fingerprint of the weights it started from, and the run prints the
length of every field's gradient at the second step: `e 0.000032|w1 0.000043|w2 0.000045|wo 0.000011|head 5.865820|gain
0.000273|t 0.000108` on this corpus. Three seeds on one arm now read `2bbbdfa9`, `37d91a82` and `9f182218` at the start
and 4.5063, 4.6706 and 4.4116 bits a symbol at the end.

**The ground the block is measured against.** The mixture on the same two files, `BACKOFF=5`, reads `INIT 2.5790` and
then **2.2084 bits a symbol** over the whole 2,192,927 positions of the price text in 2.579 s; at the byte level
`BYTES=1` reads `INIT 2.5644` and **2.1865 bits a byte** over 2,224,425 positions in 2.613 s, with weights
`0.0767,0.0767,0.2125,0.2774,0.3567`.

**The cycle, on the corrected gradient and three real seeds**: 40,000 positions, `SAMPLE=100`, 21,929 positions priced,
28,960 weights in every arm. Zero cycles 4.5045, 4.7057, 4.3999, mean **4.5367**; one cycle 4.5063, 4.6706, 4.4116, mean
**4.5295**; two cycles 4.6383, 4.6289, 4.4680, mean **4.5784**; three cycles 4.8295 on the first seed. The cycle does not
pay at this length: one cycle is 0.007 bits better than none, a tenth of the spread of the seeds, and two and three are
worse.

**Still to measure**, on this same gradient: each mode alone (`MODE=0` to `3`), the split tensor against the shared one,
the ordinary attention against the tensor's, and the divergence against none, three seeds each.

## 121 - the state's scale between two cycles, and the weight that has to pay for itself

**Two keys, both off.** `NORMSTATE=1` puts the state's own scale back between two cycles: `norm_forward(&state,
&net.gain)` with the `gain` the block already holds, so the normalisation costs no weight and the `gain` that was
already learned at the head and the feed-forward is the one it uses. It sits inside the cycle loop, after the distance
across the cycle is measured and before the `squash == 1` branch, so the distance a run prints is the distance of the
cycle as it ran and not of the row the scale produced. `DECAY=x` multiplies every weight by `1 - rate * x` after each
step, in the loop that applies the gradient. Unset, `NORMSTATE` is a branch not taken and `DECAY` is `0.0`, so the
multiply is `* 1.0`, which is exact: on one corpus, one seed and one arm, the run with neither key prints the same
`INIT`, `GRAD`, `BLOCK`, `DRIFT`, `TEACHER` and `REFERENCE` lines as the commit before it, byte for byte apart from the
seconds and the knob count. The counter's `env knobs` goes from 27 to 29, the reads being thirty-two less the three
claims that carry an override.

**A normalisation at one cycle is a normalisation of a normalisation.** The block normalises the state once more after
the cycle loop, before the head, so with `CYCLES=1` the new key applies `LN` to a row that is about to be `LN`-ed
again, and `LN(LN(x))` is `LN(x)` up to the gain's second application: the price moves in the fourth decimal
(4.5140 to 4.5141 on the small corpus, three seeds) and the key is unmeasurable there. It is a key about repetition,
and a run with one cycle cannot say anything about it. Every number below is therefore at `CYCLES=4`.

**The normalisation had no derivative.** The first version normalised in the forward pass and the backward pass walked
the state through as if nothing had happened: a straight-through identity, the same defect the morning's review found
in the residual. The analytic gradient was then the derivative of a different function than the one the price is read
from, and it showed: on the seven fields the probe reads, the analytic norm stood at 1.2439 against a numeric 1.1237 on
`e`, 1.5923 against 1.3363 on `wo`, 1.7227 against 1.7470 on `gain` and 2.4651 against 2.4430 on the tensor, worst
relative gap 9.5e-2. The backward pass now takes the gradient through `norm_backward` at each boundary, with the row and
the inverse spread the forward recorded, and the same probe reads gaps of 6e-10, 5.9e-10, 3.4e-10 and 7.9e-10 on those
four fields. The test is `the_gradient_holds_through_the_state_normalisation`: a net with two cycles and the key on, the
same seven-field probe, and a numeric gradient of zero fails it. With the boundary taken out of the backward pass it
fails at 9.473e-2; with it in, the worst gap is 6.0e-10.

**On this machine's corpus.** `CORPUS` 1,324,739 bytes of Arabic, `EVAL` 24,591 bytes, 2,715 positions priced, 40,000
steps, `D=16`, `CYCLES=4`, `CLIP=0.1`, `SAMPLE=5`, three seeds, 13,328 free variables, alphabet 216:

| arm | seed 11 | seed 22 | seed 33 |
| --- | --- | --- | --- |
| keys off | 4.5008 | 4.5539 | 4.6159 |
| `NORMSTATE=1` | 4.5891 | 4.5920 | 4.6106 |

The normalisation costs 0.088, 0.038 and gains 0.005 bits: it does not pay here, and the spread across seeds is
0.115 bits, larger than any of the three differences. The drift says the same thing in another place: with the keys off
the four cycles move 0.2668, 0.2575, 0.2513, 0.2473, and with `NORMSTATE=1` they move 0.1857, 0.4613, 0.5270, 0.6296.
The scale does not settle the repetition, it re-measures the state and lets the next cycle travel further.

**The weight that has to pay.** `DECAY=0.01`, same arm and seed: 5.5315 alone and 5.5048 above the normalisation,
against 4.5008 with neither. A pull of one percent of the rate every step is a tenth of the weight's value gone every
thousand steps, and on a corpus this size the block never earns it back.

**What this is not.** The critic's arm reads 4.7223 against 4.8264 for a gain of 0.10 bits, on its own corpus, with the
normalisation's derivative missing. That number is a run of a forward pass whose gradient was not the gradient of the
loss it is priced on, so it is not a judgement on the block and not a comparison with the table above; the corpus it
was measured on is not on this machine either. The one-cycle finding, the derivative and the two tables are the entry's
content.

`COUNTER|alphabet 216|free variables 13328|named constants 6|env knobs 29|steps 40000|positions 2715|bits per symbol
4.5008|log2(216) 7.7549|knowledge 8835|knowledge per 1000 variables 662.8751`

## 122 - a corpus learned in pieces, and the rank loop that wrapped

**The checkpoint.** `SAVE` writes the weights, the positions already learned and the rate; `LOAD` reads them back and the
step loop starts at the position the file names, not at the window. The teacher's weight falls over the corpus
(`1 - at / train_codes.len()`) and not over the sitting, so a piece sees the schedule a single pass would see. `CAP` is
the last position a sitting reads, and a resumed run adds what the state carries.

**Measured on this machine**, `D=16`, one cycle, `CLIP=0.1`, 38 symbols, 30,000 positions against the same text as
10,000 three times: 4.0470 bits a symbol both ways, and the last teacher weight 0.4618 both ways. The weights are not
bit-identical with the teacher on (`dce4603e` against `27ccc5cc`), and they are with it off: at `LAMBDA=0` the two
states are the same file, `7a8c0240`. So the seam is the teacher and not the checkpoint: `Backoff` is rebuilt from each
sitting's prefix, so the first piece learns against a mixture fitted on 10,000 positions where the single pass learns
against one fitted on 30,000. The price does not move at four decimals; the weights do. A run that needs the pieces to
join bit for bit carries the teacher in the state too, and that is not in this change.

**The rank loop wrapped.** `train[at - rank + 1..at + 1]` underflows at the first position of the loop (`at = rank - 1`):
release wraps it and the `+ 1` lands on the right index, so the line read as working; a debug build panics. Both paths
now read `at + 1 - rank`. The whole block path was run in a **debug** build afterwards - plain, resumed, and each mode
alone - and the counts path too, with no overflow panic in any of them.

**The seed reaches the weights it may.** `w1`, `w2`, `wo`, `head`, `gain` and `t`, each from its own salt, and `e`,
`pe`, `symbol_point` and `talk` are untouched: the representation of a symbol is the rule it was. The head starts with
every row the same vector, so `INIT` is still `log2(alphabet)` exactly, and the fingerprint line names the point the run
started from.

**The operator's numbers, not mine**: 4.8020 bits a symbol at 40,000 positions, 4.1726 at 250,000, 3.9444 at a million,
against a mixture at 2.2084; the gap is 1.74 bits and more data does not close it.

**The mixture in the state.** A checkpoint that carries the weights and leaves the teacher out resumes against a different mixture: `Backoff` is fitted from a prefix of the learning text, and the prefix a resumed sitting sees is not the prefix the first sitting saw. The state now carries the mixture too - the counts of every rank, the unigrams and the fitted weights - in a section after the weights in the same file, sorted by key so the same counts write the same bytes and the file has a fingerprint.

Measured on this machine, `D=16`, one cycle, `CLIP=0.1`, 38 symbols, the teacher on: 30,000 positions in one sitting and 10,000 three times now write the **same file**, `679ffbbb`, with the same weights `dce4603e`, the same 4.0470 bits a symbol and the same last teacher weight 0.4618. Every piece named `CAP=30016`; without it the first piece fits the teacher on its own 10,016 positions and the pieces are a different experiment, which is a property of the design and not of the checkpoint.

The file grows with the mixture and not with the weights: 61,080 bytes of weights alone, 394,105 with a mixture fitted on 30,000 positions (333,018 of it mixture), 1,366,368 with one fitted on 300,000 (1,305,283). At this alphabet that is about four bytes a position, so a ten-million-position text carries a state of roughly forty megabytes. The mixture stays inside the file.

## 123 - every number before #192 is void, and why

The prices this log recorded before PR #192 are not comparable with the ones after it, and they must not be quoted
beside them. Two defects ran through them at once.

**The counts path had no bigram.** The counts arm priced a window with `ranks[1]` never filled, so the highest rank
the counts saw was a trigram where the model it was compared against read one longer, and the mixture's own price was
the trigram's while it was described as the full backoff. A counts number from that arm is a different model's number.

**The counts price was not normalised.** The mixture's mass summed to 1.299, not 1, so every price on that arm was
optimistic by 0.38 bits a symbol. The defect made the counts look better than the model they were compared with by
more than a third of a bit, which is the size of the effect being argued about.

**And my own learning text carried the eval.** `/tmp/big.txt` was 2.0 MB assembled with the test file inside it, so a
block trained on it had already read the positions it was priced on. The numbers from that file are memorisation, not
generalisation, and they are void with the rest.

What is safe to quote is what was measured after #192, on `/tmp/train.txt` (1,944,002 bytes, five files, the eval
excluded) against `/downloads/arabic_test_clean-1e7336f0.txt`: counts order 5 at 3.1058 bits a symbol normalised
(2.7282 raw), order 7 at 2.9228 (2.3217 raw), the block alone at 7.3689 after 30,000 steps, and the block with the
mixture at 2.8987. Every one of those carries its `V` in bytes and its `J = H*N + 8*V` at a named `N`.

The rule from here: a number is quoted with the file it was measured on, the `N` it was priced at, the arm and the
knobs that produced it, and its `COUNTER` line. A number that cannot name those is not evidence.

## 124 - the symbol's share of the row, and the code that cannot carry it

**Re-measuring a row to one length erases the place.** The input row is the code plus the positional encoding. Building
it as `e/|e| + p/|p|` makes the symbol half of it, and it also destroys the only thing that separates one window from
another: at a hundred windows and one cycle the states came out **0.0000** apart, and one changed symbol moved the
state and the logits by nothing at all. The encoding's per-place lengths were carrying the place. The measure is off
and stays off.

**A fixed factor keeps the direction.** `EMB` multiplies the code and leaves the encoding alone. At a hundred windows,
one cycle, `UNIT=1`, `INJECT=1`:

| `EMB` | mean state distance | one changed symbol moves the state | moves the logits |
| --- | --- | --- | --- |
| 1 | 0.4140 | 0.4195 | 1.2778 |
| 4 | 1.6557 | 1.5941 | 2.7473 |
| 12.8 | 2.9258 | 2.2856 | 6.2510 |

The distance and the sensitivity both rise with the factor, and the price does not follow: memorising 2,191 positions
in 4,000 steps gives **7.6216** bits a symbol at one, **7.4516** at four and **7.6892** at 12.8, against `log2(257)`
8.0056. Four is the best of the three and 12.8 is worse than the arm it was meant to improve. The distance was a proxy
for signal, not the thing being bought.

**And the code is one number.** `symbol_point` gives six numbers, and the embedding takes four of them into one sum,
`value + coefficient/2 + dual/8 + ones/16`, laid on a pattern that depends only on the column's index: `(1, 1/2, 1/4)`
repeated. So every symbol's row is the **same direction** at a different length, and the row is rank one across the
alphabet. Of the 257 symbols, **130 distinct embeddings** exist and 253 of them share their embedding with another
symbol: `low` and `middle` trade off against each other in that sum. Scaling the row cannot fix a code that carries one
number, and normalising it takes even that number away.

## 125 - the ceiling in the code, not in the block

The alphabet is 257 symbols and the block can tell **130** of them apart. Not 130 by accident of a measurement or of an
order: the embedding takes `symbol_point`'s four numbers into one sum, `value + coefficient/2 + dual/8 + ones/16`, and
lays that sum on a pattern that depends only on the column's index, `(1, 1/2, 1/4)` repeated across the width. So the
row of a symbol is a single number on a single direction, and every symbol with the same number has the same row.

Counted three ways, all 130: by the sum, by the sixteen numbers rounded to twelve places, and by the same sixteen after
shuffling the alphabet. The cosine between every one of the 32,640 pairs of rows is 1.000000, the angle zero degrees in
all of them. One symbol, code 0, has a row of length zero.

**What that means for every number this log records.** `EMB`, `INJECT`, `HEAD_SCALE`, the number of cycles, the order
of the mixture: none of them moves that ceiling. A block reading a row that carries one number per symbol can order
symbols by that number and cannot separate two that share it, so 127 of the 257 symbols are indistinguishable from at
least one other at the same place in the window. The ceiling is in the conversion from symbol to row, not in the
tensor, not in the attention, not in the head. Raising the factor raises the number; it does not give the symbol a
direction.

Nothing here was changed: the representation of a symbol is the user's decision.

## 126 - the cell's own weight, the cut that covered half the cycle, and the second measure before the head

**The cell's weight is learned.** `conv_forward` divided by the number of cells the step read, so a cell was worth
`1/K` because of how wide its band is and not because of the text: the four- and five-dimensional steps read more
cells and added 0.2% and 0.05% of the state. Each cell now carries its own weight, started at one over its band's
width so the first step is the one the division gave, with its gradient the contraction before the weight scaled it.
`UNIT`, which re-measured every step to one length, is gone: it made the five steps equal by hiding the count instead
of pricing it.

**The cut covered half the cycle.** A cycle is five steps and `KEPT` defaulted to 8, so a two-cycle run cut the
backward inside the second cycle and trained half a block while pricing all of it. The cut now covers every cycle.

**The measure before the head stays.** Reading the state as it stands was the candidate. On 2,191 positions in 4,000
steps: 8.0131 before training and 8.3926 after with the measure left out, against 8.0805 and 7.8905 with it. Leaving
it out does not free the state's magnitude, it lets the head read a vector that grows with `INJECT` and the price ends
worse than uniform. `PREHEAD=1` keeps the arm that leaves it out.

**What the block buys, on the clean eval.** 6,786 positions, 4,000 steps, `EMB=4`, `INJECT=1`, one cycle: 8.0804
before training and **7.6057** after, so the block moves the price 0.47 bits. The states of a hundred windows are
0.5480 apart and one changed symbol moves the logits 1.0831.

## 127 - the two branches at the gain's scale, and a curve that turns up

**The branches were along for the ride.** The attention added 0.24% of the row's energy and the feed-forward 0.38%, so the
block was a raw sum with two branches underneath it. Each branch is now measured to the scale the gain already sets
before it is added, and the backward goes through that measure on both: into the branch, into the `wo` and `w2` behind
it, and into the `gain`. `BRANCH=0` leaves the raw sum.

On the clean eval at 6,786 positions, one cycle, `EMB=4`, `INJECT=1`, `PRIOR=0`:

| arm | INIT | 5,000 | 10,000 | 15,000 | 20,000 |
| --- | --- | --- | --- | --- | --- |
| `BRANCH=0` | 8.0804 | | | | |
| `BRANCH=1` | 7.9955 | 7.8518 | 7.6518 | **7.2083** | 7.2825 |

The branch measure buys 0.07 bits at 4,000 steps and 0.79 by 15,000, and then the curve **turns up**: 7.2083 at fifteen
thousand becomes 7.2825 at twenty. The price getting worse with more training is a property of this arm, not of the
number of steps: something in the walk is undoing what it learned after fifteen thousand positions.

## 129 - the step is the mean of sixty-four windows, and the cap that stopped the walk early

**A step read one window.** The gradient of a single window is mostly the noise of that window: the main line measured
the signal at 6% of the step, and at sixty-four windows it is 56%, with the rate untouched. `BATCH` is now the default
at 64.

**The cap counted steps and not positions.** `CAP` was computed as `already + steps + window`, so with a batch the walk
stopped after a sixty-fourth of the steps it was asked for and the settings line printed the number it asked for, not
the number it read. It is `steps * batch + window` now, and the saved position count is `steps * batch` too, so a
resumed sitting continues where the walk actually got to.

**And the batch settles the two knobs.** Four arms on the held-out 100,000 characters (99,919 positions priced), 1,000
steps of 64 windows, mean of the last three points with its range:

| arm | mean of the last three | range |
| --- | --- | --- |
| `BRANCH=0 PREHEAD=0` | 7.2341 | 0.1102 |
| `BRANCH=1 PREHEAD=0` | 7.2832 | 0.2130 |
| `BRANCH=0 PREHEAD=1` | 7.2614 | 0.1941 |
| `BRANCH=1 PREHEAD=1` | 7.2416 | 0.0824 |

Every pair differs by less than the range of the points it is made of, so **none of these differences is measured**.
That includes the one the single-window ground gave a clear answer for: with one window a step, leaving out the measure
before the head cost 0.78 bits; with a batch of sixty-four it costs nothing measurable. The batch is what the measure
was paying for, and the two knobs it was hiding are no longer separable.

## 130 - the held-out text is not clean at the window, and how much of it is

**The check I ran was too weak.** I sampled forty windows of sixty characters, found none of them in the learning text,
and called the split clean. The model does not read sixty characters: it reads sixteen symbols. At the length it reads,
a held-out text assembled from the tail of the same corpus carries windows the walk has already seen.

Counted over every window of the held-out hundred thousand characters against the learning text:

| the window the check reads | windows | found in the learning text | absent |
| --- | --- | --- | --- |
| 5 symbols (the mixture's order) | 99,996 | 64,124 (64.13%) | 35.87% |
| 8 symbols | 99,993 | 12,577 (12.58%) | 87.42% |
| 16 symbols (the block's window) | 99,985 | 1,266 (**1.27%**) | **98.73%** |

So at the block's window the ground is 98.73% unseen, and at the mixture's order it is 35.87% unseen. A price from the
counts arm on this text is mostly a price on contexts the counts have already read; a price from the block is not.

`CLEAN=1` builds the set of windows the learning text contains and prices only the positions whose window is absent
from it. It leaves out 1,266 of 99,919 positions, and the four arms move by less than their own ranges:

| arm | all positions | unseen windows only |
| --- | --- | --- |
| `BRANCH=0 PREHEAD=0` | 7.2341 (0.1102) | 7.2262 (0.1105) |
| `BRANCH=1 PREHEAD=0` | 7.2832 (0.2130) | 7.2758 (0.2147) |
| `BRANCH=0 PREHEAD=1` | 7.2614 (0.1941) | 7.2533 (0.1978) |
| `BRANCH=1 PREHEAD=1` | 7.2416 (0.0824) | 7.2332 (0.0827) |

The difference between the two grounds is 0.008 bits against a range of 0.11: **not measured**. Every price in this log
taken before this entry is on a ground that is 98.73% unseen at the window the block reads, and the numbers from the
counts arm are on a ground that is 35.87% unseen at theirs.

## 131 - `talk` prints spaces, and the chain that makes it

The path is not weak; it does nothing. Read off the run, not off a reconstruction: the state's length is **2.0589**
against the points' **30.7898**, the spread of the scores is **1.5e14**, **8 of 8** rows carry a single live symbol, and
the rank of the score vectors is **3 of 257**. The output is eight spaces.

The chain: four points turned sixty degrees apart sum to zero, so the state is zero; a zero state makes every score a
function of the symbol alone, so the top score never changes; the same symbol is said at every step; the walk is a
fixed point that prints the alphabet's first symbol, which is a space.

Nothing here was changed: the user's word is that this path stays as it is.

## 132 - the counts on the ground the block is priced on

The counts arm read contexts the learning text already contains: at order five, 64.13% of the held-out windows are
windows the counts have counted, so its price was mostly a price on contexts it cannot be wrong about for its own
reason. `CLEAN=1` now prices the counts only on the positions whose `order`-symbol context is absent from the learning
text, the same rule the block's price uses.

| arm | all positions | unseen contexts only | the gap |
| --- | --- | --- | --- |
| counts, order 5 | 3.2039 on 99,995 | **4.4007 on 35,851** | +1.1968 |
| counts, order 7 | 3.0036 on 99,993 | **3.4252 on 76,317** | +0.4216 |
| block, `BRANCH=0 PREHEAD=0` | 7.2341 on 99,919 | **7.2262 on 98,653** | -0.0079 |

So the contamination in the counts numbers is **1.20 bits at order five and 0.42 at order seven**, and in the block's
number it is nothing measurable. Every comparison this log made between the block and the counts put a clean number
against a contaminated one, and the counts' side was the contaminated one.

On the same clean ground the gap is **2.83 bits** at order five (7.2262 against 4.4007) and **3.80** at order seven.
Smaller than the 4.03 the contaminated ground gave, and still the size of the whole argument.

The counts price is deterministic: the same text gives the same number, so it has no range; the size of the set it is
priced on is the honest qualifier, and at order five that is 35,851 positions out of 99,995.

## 133 - the ladder, and the verdict it carries

Every number on the clean ground: the held-out hundred thousand characters with the positions whose context the
learning text already contains left out (`CLEAN=1`), one cycle, `EMB=4`, `INJECT=1`, `BRANCH=0`, `PREHEAD=0`,
`BATCH=64`, `D=16`, and the block's arm read after a hundred thousand positions (a mean of its last three points).

| what | bits a symbol |
| --- | --- |
| uniform, `log2(255)` | 7.9944 |
| the block on `main`, 100,000 positions | **7.1239** (range 0.0278) |
| the block on `lane/symboldir129`, the same | 7.2548 (range 0.0857) |
| the unigram alone | **5.2397** |
| the counts, order 5, unseen contexts only | **4.4007** |
| the counts, order 7, unseen contexts only | **3.4252** |

**Seven defects were found and fixed today, every one of them real**: the counts path had no bigram, the counts price was
not normalised, my own learning text carried the eval, the head's rows started identical so the block's gradient was
exactly zero, `CLIP=0` was a zero step, the loop walked the corpus once, the cell weight was decided by a cell count.
Each was measured before and after. After all of them the block is **1.88 bits behind the unigram**, which is symbol
frequencies and nothing else.

The symbol's row was then fixed as well: the alphabet went from one direction to 257, and the current symbol's share of
the state it produces from 0.8% to 62%. The price **got worse**, by 0.117 bits at a hundred thousand positions with the
ranges 0.028 and 0.086, so that is measured and not noise.

**The verdict: this is not an eighth defect.** A shape that carries the symbol to the head and still cannot beat a
unigram count is a shape that does not work, and repairing it further is spending on a design whose parts have each been
made correct. Both branches are kept: `lane/symboldir129` for the row, `lane/stateprobe133` for the probe that measures
what a symbol at each end of the window moves. The fix is proven to deliver the symbol and proven not to pay here, which
is the kind of result a different shape can use.

The review question, not the implementation: what would have to be different about the block for the price to reach a
unigram's, given that the symbol now arrives, the branches are measured to the gain's scale, the step is the mean of
sixty-four windows and the gradient through every added term is checked against finite differences.

## 134 - the symbol's own way to the logits

Everything the block knows travels from the row through the state and out of the head, and a count of how often a
symbol occurs is not something sixteen numbers carry well. `direct` puts two coefficients on the logits without passing
through the state: one for the symbol just read, one for every other symbol. Two free variables, sixteen bytes in `V`,
and their gradient is the loss's own gradient at the logits.

Measured on the clean ground, 100,000 positions, `BATCH=64`, `D=16`, `BRANCH=0`, `PREHEAD=0`:

| positions | `main` | with the direct path |
| --- | --- | --- |
| 10,000 | 7.3851 | 7.4164 |
| 30,000 | 7.4302 | 7.6114 |
| 60,000 | 7.2490 | 7.2746 |
| 100,000 | 7.1144 | 7.1524 |

Mean of the last three: 7.1239 on `main`, 7.1759 here, against a unigram at 5.2397. The two coefficients buy nothing:
the difference is 0.052 against ranges of 0.028 and 0.072, so it is **not measured**, and it is certainly not the
1.88 bits that separate the block from a unigram. A model that can only say "this symbol repeats" is not a count of
symbols.

## 136 - the clip from the gradient's own distribution, and why the fixed one is not arbitrary

`CLIP_AUTO` sets the clip from the norms of the first thousand steps instead of from a number chosen before the run:
`CLIP_AUTO=1` takes the ninety-ninth percentile, `CLIP_AUTO=median` takes three times the median.

| rule | the clip it chose | the price at 100,000 | 200,000 | 300,000 |
| --- | --- | --- | --- | --- |
| `CLIP_AUTO=1` | 2.39e11 | 17.0384 | 19.7821 | 25.0185 |
| `CLIP_AUTO=median` | 167.702 | 17.0384 | 19.7821 | 25.0185 |
| `CLIP=1` (the fixed one) | 1 | 6.7507 | 6.3304 | 6.2040 |

The first thousand steps produce gradient norms with a median of **55.9**, a ninety-ninth percentile of **2.39e11** and a
largest of **1.2e31**. Both rules choose a clip far above one, and both runs leave the price at seventeen bits and rising:
the walk diverges.

**So the fixed `CLIP=1` is not an arbitrary constant.** The gradient's own scale is fifty-six times it, and the clip is
what makes the step a fifty-sixth of the gradient. Any rule that reads the clip off the distribution reproduces the
scale that diverges. The number that needs explaining is the rate, not the clip: at `RATE=1` with `CLIP=1` the step is
`1/56` of the gradient, which is the rate the run actually uses.

## 137 - the rate from the gradient's own size

With the clip at one, the step is `rate / |g|` of the gradient, so the rate is the number that carries the whole scale
and the clip is only a safety. `RATE_AUTO=1` sets the rate to one over the median norm of the first thousand steps and
leaves the clip at one.

| arm | the number it chose | 100,000 | 200,000 | 300,000 |
| --- | --- | --- | --- | --- |
| `RATE=1`, `CLIP=1` | rate 1 | 6.7507 | 6.3304 | 6.2040 |
| `RATE_AUTO=1`, `CLIP=1` | median 7.827808, rate 0.127750 | 6.7747 | 6.3456 | 6.2467 |

The median is 7.83 and not 55.9: the fifty-six came from a run with no clip at all, where the norms run away before the
thousandth step. Under the clip the median is the size of a clipped gradient, and one over it is a rate of 0.128, eight
times smaller than the fixed one - and the price lands 0.043 bits away at three hundred thousand positions, inside the
spread of either arm.

So the two numbers are one number: the fixed `RATE=1` with `CLIP=1` is the same walk as a rate of one over the median
norm. The constant is the rate's, not the clip's.

## 138 - the transformer, written out: heads, feed-forward, residuals, layer norm, layers, AdamW, and a sampler with a temperature

**What it is.** A second model beside the block, on the same alphabet, the same corpus and the same price: a learned
embedding, a sinusoidal position, `LAYERS` blocks of masked attention with `HEADS` real heads of `D / HEADS` columns each, a
residual and a layer norm before the attention and before the feed-forward, a feed-forward of `FF` columns with the Gaussian
error linear unit, a last layer norm, and a head onto the alphabet. The walk is AdamW with a bias correction and a decoupled
weight decay, and `GEN` samples from the model with a temperature instead of printing the nearest symbol.

**The derivative, checked before the price.** `GRADCHECK=1` prints the analytic length of every group against a central
difference on the same window, and the test `the_gradient_of_every_group_is_the_numeric_one` does the same on a tiny model.
On a window of nine codes with `D=8`, two heads and two layers: `emb` 5.532132e-1 against 5.532132e-1, `head` 1.628897e0
against 1.628897e0, `gf` 2.041723e-1, `bf` 2.520509e-1, `wq` 4.359315e-2, `wk` 3.994075e-2, `wv` 4.447312e-1, `wo`
5.009125e-1, `g1` 6.933342e-2, `b1` 7.901781e-2, `w1` 3.312870e-1, `c1` 9.902608e-2, `w2` 7.855843e-1, `c2` 3.668245e-1,
`g2` 7.025159e-2, `b2` 6.624689e-2 - numeric against analytic, equal to six decimals in every group.

**Two things the check caught.** The layer norm's backward was reading the row the norm produced and not the row it took its
mean and spread on, and the price is in bits while the derivative of a natural logarithm is `p - one`, so every group was
short by `ln 2`. Both were found by the check and not by the price: the price fell either way.

**The measurement.** `CORPUS` and `EVAL` as everywhere else, `EVAL_CHARS` the slice of the eval the price is read on,
`SAMPLE` the stride of the windows. `INIT` is the price before any training, `AT` the price every `EVAL_EVERY` steps with
the gradient's length, and `TRANSFORMER` the price after the walk with the weights and the seconds.

**The rate's own curve.** A fixed rate walks a transformer off the price it reached: at `RATE=3e-4` the small model reads
4.0079 at a thousand steps, 4.2690 at two thousand and 3.9012 at seven, and the number is as loud as the walk. `WARM` and
`SCHEDULE_STEPS` give the rate a straight line up and a straight line down to a tenth of itself, and the same model at
`RATE=1e-3` with `WARM=200` and `SCHEDULE_STEPS=14000` reads 4.0048, 4.0414, 3.8353, 3.8217, 3.9052, 3.7158, 3.7308 - the
same seven thousand steps, 0.17 bits lower and quiet.

**A walk longer than one sitting.** `SAVE` writes the step AdamW has taken, every weight and both moments, and `LOAD` reads
them back, so a walk of twenty-one thousand steps is three pieces of seven and not one sitting that has to fit in a minute.
The small model, `RATE=1e-3`, `WARM=200`, `SCHEDULE_STEPS=21000`: 7.0837 before any training, 3.7376 at seven thousand,
3.6461 at fourteen, 3.5301 at twenty-one, with the lowest point read 3.3272 at twenty thousand. The price is still falling
at twenty-one thousand and the count's rank seven on this text is 2.2447.

**Two faults the audit found, and what they cost.** The salts were `10 + l` with six to a layer, so `layer[l + 1].wq` was
`layer[l].wk` to the bit: the second layer was the first with the names moved. They are `10 + l * 8` now, and the two
layers' gradients at the same position differ (layer0 `wq` 5.030049e-2 against layer1 `wq` 2.169886e-2). The gradient check
compared the length of a group and not its elements, and it named eleven groups by an index that did not match
`Grads::fields`, so the second layer was never checked: it now walks every field of `Grads::fields()` and every element,
prints the worst element and its index, and fails a group that is only right on average. On the fixed model every field of
both layers matches its own numeric derivative to 1e-9.

**The walk again, from zero, on the fixed seeds.** `D=64`, two layers, four heads, `FF=256`, `RATE=1e-3`, `WARM=200`,
`SCHEDULE_STEPS=21000`, 7,936 positions of the eval: 7.0840 before any training, 3.7626 at seven thousand, 3.5127 at
fourteen, 3.3932 at twenty-one. The numbers of the broken seeds (3.7376, 3.6461, 3.5301) are void.

**The symbol as a point of the Eisenstein integers.** `ARM=point` replaces the learned table with a map from the index to
the pair `(a, b)` with `index = a + 64 * b`, and the four numbers the network reads are `a`, `b`, the norm `a*a + a*b + b*b`
and the angle of `a + b*w` in the plane. `ARM=both` adds the point's projection to the table and `ARM=table` is the table
alone. The map back is the same arithmetic, and the run prints it: `ENCODING|255 of 255 indices come back from their pair`.
The gradient of the projection is checked with every other group, element by element: on a window of nine codes `proj` reads
3.148540e0 numeric against 3.148540e0 analytic in the `both` arm and 3.380823e0 against 3.380823e0 in the `point` arm.
The price before any training on the clean ground, `D=64`, two layers, four heads: 8.2227 with both and 8.2226 with the
point alone, against `log2(255)` 7.9944.

**The rank of the symbol space, measured.** The representation of the 255 symbols as the model reads it, before any
training, has its singular values read off its Gram matrix: the learned table gives 64 above 1e-8 with the largest 1.3838e0
and the smallest 4.661279e-1 - full rank. The point alone gives four (5.0506e2, 4.0764e1, 2.3191e1, 9.1687e0) and then a
cliff to 8.5927e-6: the four numbers are the pair, the norm and the angle, and the norm and the angle are functions of the
pair, so the symbols span four directions and not sixty-four. The two together are full rank again, because the table is.

**The bound comes from the law.** The index is written on the lattice of the Eisenstein integers, and the extent of the
square it is written in is not typed: the lattice packs the plane at `k = 3` with a cell of area `sqrt(3)/2`, so `n` symbols
want an area of `n * sqrt(3)/2`, a disc of radius `sqrt(area/pi)` and an extent of twice that. At 255 symbols the area is
220.8, the radius 8.38 and the extent 16.77, which the code rounds to 16 - the number the operator asked for. The extent
grows as the square root of the alphabet, so the encoding accepts any symbol count without the model growing with it, and
the map back is checked at 2, 16, 116, 255 and 1024 symbols.

**The three arms on the clean ground**, `D=64`, two layers, four heads, `SEQ=64`, `RATE=1e-3`, `WARM=200`,
`SCHEDULE_STEPS=12000`, seed 11, 11,904 positions of the eval: the table reads 7.9877 before training, 7.6190 at six
thousand steps and 8.1871 at twelve; the point reads 8.2674, 7.2469 and 7.6288; the two together read 8.2675, 6.9492 and
7.4802. At six thousand steps the point beats the table by 0.67 bits and the two together beat it by 0.67, and every arm
gives back most of what it gained by twelve thousand.

**The rising price is memorising, and the two curves say so.** The same run prices the eval and a fixed slice of the text
it is reading: `ARM=both`, `D=64`, two layers, `RATE=1e-3`, `WARM=200`, `SCHEDULE_STEPS=12000`, 7,872 positions each,
`WD=0.01`. At a thousand steps the eval reads 7.3572 and the seen text 3.8576; at two thousand 7.5559 and 3.6705; at three
7.8423 and 3.5798; at four 8.1563 and 3.4199; at five 8.1822 and 3.2777; at six 8.2785 and 3.2226. The seen text falls by
0.64 bits while the eval rises by 0.92: the model is learning the text and not the language. Ten times the weight decay
(`WD=0.1`, the point arm) keeps the shape - 7.4433, 7.1434, 7.5469, 7.6149, 7.8504, 7.9370 against 4.2950, 3.9764, 3.8794,
3.7861, 3.7531, 3.7163 - and only moves the best point from one thousand steps to two.

**The table is out of the default, by the operator's decision and not by a measurement of this entry.** The learned table
grows with every symbol the alphabet gains and the point does not: 132,480 weights against 116,160 at 255 symbols, and the
gap widens as the alphabet grows. `ARM=table` and `ARM=both` stay for the experiment. The measurement that exists is
consistent with the table memorising - `both` 6.9492 against `point` 7.2469 at six thousand steps - but it is one seed on a
text that every arm overfits, so it is not the reason the table is out.

## 139 - the corrections to 138, and the ground each number of it stands on

**Two grounds are in 138 and the entry does not say which is which.** The walk to twenty-one thousand steps starts at
`INIT` 7.0840, and `log2(116)` is 6.8580, so that walk is on the 116-symbol text. The three arms at twelve thousand steps
start at `INIT` 7.9877 and 8.2674 and 8.2675, and `log2(255)` is 7.9944, so those are on the 255-symbol ground. The two sets
of numbers are not comparable and were not meant to be, but the entry puts them in one breath. **How a number's ground is
known: its own `INIT`.** An `INIT` near 6.8580 is the 116-symbol text and an `INIT` near 7.9944 is the 255-symbol one, and a
number without its `INIT` cannot be placed.

**The point's win over the table at six thousand steps is 0.3721 bits and not 0.67.** The table reads 7.6190, the point
7.2469 and the two together 6.9492 on the 255-symbol ground. `7.6190 - 7.2469 = 0.3721` is the point's win and
`7.6190 - 6.9492 = 0.6698` is the two-together's win; 138 gave the second number to the first arm.

**`3.3272` at twenty thousand steps is void.** It is the lowest reading of the run whose seeds were broken, and the run's
other readings - 3.7376, 3.6461, 3.5301 - are declared void two paragraphs later. The valid walk on the fixed seeds is
3.7626 at seven thousand, 3.5127 at fourteen and 3.3932 at twenty-one, on the 116-symbol text with `INIT` 7.0840, and it is
the **table** arm: `ARM=point` arrives later in the same entry as a separate experiment.

**What is still missing.** No run in this log holds one ground, one evaluation slice and one step count across three seeds,
so the spread a seed is worth on the transformer is not measured, and a difference smaller than that spread is not a
difference. That measurement is the next entry.

## 140 - the ground is the alphabet the run prints, not the price it starts at

**139 said a number's ground is known from its `INIT`, and that is wrong as an equality.** `INIT` is the model's own price
at its random start, and a random start is above the uniform price and not at it: on the 116-symbol text the run prints
`alphabet 116`, `log2 6.8580` and `INIT` 7.14, and on the 255-symbol ground it prints `alphabet 255`, `log2 7.9944` and
`INIT` 8.21 with the same 8000-symbol slice. Both starts sit about a fifth of a bit above their own uniform, so an `INIT`
is a start and not a floor. **The ground is the alphabet the run prints and its `log2`; the uniform is that `log2`; the
`INIT` is the walk's first price and is read beside them.**

**The evaluation slice is not the alphabet.** `EVAL_CHARS=8000` on the 116-symbol text holds 61 of its 116 symbols, with 1
to 1379 positions a symbol; on the 255-symbol ground it holds 73 of 255. A price on such a slice is a price on a skewed
part of the alphabet, and two runs with different slices are two grounds however equal their alphabets are.

## 141 - the window of four points loses, and it is still in the code with the default that lost

**Measured, one text and one slice:** the lift reading four points instead of one costs **0.58 bits** - 4.12 at `WINDOW=1`
and 4.70 at `WINDOW=4`, same seed, same 3584 positions, same 1500 steps - and the rank of the symbol space reads 63 at four
against 64 at one. **Why:** the attention already reads every position before this one, so a window on the input row adds
weights and not information.

**The state of the code is worse than the number.** `WINDOW` defaults to four in `src/bin/transformer/mod.rs`, which is the
value that lost: every run on `main` is running the arm this measurement closed. The removal was written, measured against
and then never pushed, so it comes out in a commit of its own and not by a default moved back to one.

## 142 - local objectives steady the gradient and lose the price

**The walk was cut into three that do not talk.** The head's cross-entropy stops at the head; the attention block is asked to
give its values back, `||wo·att − v||²`; the feed-forward is asked to give its row back, `||w2·gelu(w1·bn) − bn||²`. No
block's error is multiplied by the next block's weights, which is the path that grew the joint walk's gradient to 55.

**Measured, one ground and one slice.** D=20, layers 1, heads 4, ff 224, 14,864 weights, SEQ 64, rate 3e-4, warm 200, seed
11, `CLIP=100`, 199,936 positions of evaluation.

The gradient: 7.97e-1 at 3000, 7.58e-1 at 6000, 7.27e-1 at 9000, 8.31e-1 at 12000, 8.52e-1 at 18000, 8.28e-1 at 24000. It
never reaches the clip, and it does not grow.

The price: 4.6270 at 3000, 4.5111 at 6000, 4.4743 at 9000, 4.5200 at 12000, 4.4592 at 18000, 4.4717 at 24000.

**The joint walk on the same ground, same weights, same seed, `CLIP=100`:** 4.1850, 3.9440, 3.8748, 3.8676, 3.8051, 3.7746
at the same steps, with the gradient 2.54, 5.71, 7.49, 19.15, 10.26, 28.93.

**So the cut buys stability and costs 0.65 bits.** At 18,000 the local walk reads 4.4592 against the joint walk's 3.8051, and
its gradient is 8.5e-1 against 1.03e1. A gradient that is steady because nothing downstream is asking the block for
anything is not the same as a gradient that is steady because the walk has settled, and the price is what tells the two
apart: the local walk never beats the joint one at any of the six points.

**What it says for the next shape.** The blocks have to be given a target that carries what the head wants, not a target
that only asks them to reconstruct themselves; a reconstruction target is satisfied by a block that keeps its input.


## 143 - the alphabet from the learning slice: measured here, and the declared pair does not hold

**The change.** `encode` built the alphabet from the whole corpus file, so 31 of the model's 150 outputs had no example in
the slice the walk read. The alphabet is built from the learning slice now, and the unknown symbol stands for everything
the slice never shows.

**Measured here, both arms run on this machine.** `big_enpt.txt` sha `b65590f6…` (9,401,839 bytes) and
`big_enpt_eval.txt` sha `9356d561…` (203,737 bytes), `SEQ=64 D=20 LAYERS=1 HEADS=4 FF=224 RATE=3e-4 WARM=200 STEPS=100000
CLIP=100 EVAL_CHARS=200000 TRAIN_CHARS=4000000`, 199,936 positions of evaluation, one core:

| arm | alphabet | weights | bits a symbol | mean abs w |
| --- | --- | --- | --- | --- |
| `main` 6f9ff73, alphabet from the whole file | 150 | 15,544 | 3.1685 | 0.382485 |
| `main` 77ae064, alphabet from the learning slice | 120 | 14,944 | 2.9760 | 0.382390 |

**The pair in the commit message of 77ae064, 3.4839 to 3.0853, is not verified.** It is the executor's run: neither end of
it is what this ground gives, and the size of the move is not either - 0.1925 bits here against the 0.3986 declared. The
direction holds: the slice's alphabet lowers the price.

**Why the alphabet reads 120 here and 119 in the declared run.** The first 4,000,000 characters of `big_enpt.txt` hold 119
distinct symbols, and the fix appends the unknown placeholder to them, so the model's alphabet is 120. The declared 119
counts the slice without the placeholder. Both runs read the same slice.


## 144 - the two-level model's 2.9210 at 300,000 steps: verified on this machine

The price at 300,000 and at 500,000 steps came out 2.9210 twice while the weights moved, which is either a plateau or a
pricing that stopped reading the weights. `hier` prints the mean absolute weight beside the price, shakes one weight and
prices before and after, and prints the curve at named steps, so the two can be told apart. The number below was run here,
not carried over.

**The run, by its settings.** `TRAIN_CHARS=4000000 EVAL_CHARS=200000 D=20 MAXLEN=36 WINDOW=12 SEED=11 STEPS=300000`, no
`INPUT` (the learned table), on `big_enpt.txt` (sha `b65590f6…`) and `big_enpt_eval.txt` (sha `9356d561…`), one core:

```text
HIER|alphabet 120|d 20|max word 36|words 1287154|eval words 63435|window 12|steps 300000|rate 0.0003|seed 11|measured
INPUT|the learned table|bound 12|measured
HIERPRICE|bits per symbol 2.9210|positions 199911|seconds 248.804|the price after the walk|measured
```

2.9210 bits a symbol on 199,911 positions, 248.8 seconds for the walk.

**The curve near the end:** 2.9017 at 296,000, 2.9073 at 297,000, 2.9012 at 298,000, 2.8837 at 299,000. It turns around
2.88 to 2.91 rather than settling on one value, and the weights are still moving, so the plateau is the price and not the
pricing.

**Two counts, one run.** The `AT|` lines price a sample of 1,341 positions while the walk is going; the final `HIERPRICE`
prices all 199,911. They are the same run and the same weights, and the two position counts are a sample and the whole
slice, not two measurements that disagree.

## 145 - Law 5 in its current shape: a cell costs its read, in the share of positions it is read

Law 5 was written as `J = H·N + 8·V`, and that is the form every entry before this one was decided under. The shape the
run prices with now is the one `gate` carries (`src/bin/gate.rs`, `cell` and `bar`):

```text
J = H·N + 8·V + c·(T + rho·B)
```

`H` bits a symbol, `N` positions, `V` cells, `T` MACs a position, `B` bytes the forward actually reads a position, `c`
the price of one MAC in bits, `rho` the price of one byte in MACs. The old form is the special case `c = 0`.

**The constants, measured, not chosen.** `rho = 0.473` MACs a byte on the 4.76 MB buffer (0.4775 on the 44 kB one, and
the two are the same number within their spread), and `c = 2.1e-5` bits a MAC. `c·rho = 9.933e-6` bits a byte.

**A cell is not read at every position.** The read is `w` bytes times `c·rho`, where `w` is the bytes the weight occupies
in the run - `8` because the tree stores `f64` (`Weights` is `Vec<f64>`, `Floats` is `&[f64]`) - and a cell a position does
not read is not moved there. So a cell read in a share `s` of the positions costs `8/N + s·w·rho·c` bits a position, and
the every-position form is an **upper bound** and not the value.

**On the walk this is measured on** (`N = 1,192,559`, `V = 10,308` cells). A cell is read at every position, in a share
of them, or not at all: the character level's attention is read everywhere, the word level's matrices once a word and not
once a position - `f = 1/L = 0.379` - and `lift` is not read at all when its three keys are off.

| group | cells | read | bits a position |
| --- | --- | --- | --- |
| the symbol table | 560 | every position | 0.0483 |
| the head | 560 | every position | 0.0483 |
| `pos` | 240 | every position | 0.0207 |
| `lift` | 80 | never | 0.0005 |
| the character level's attention | 1,600 | every position | 0.1379 |
| `wc` | 400 | once a word, `f = 0.379` | 0.0147 |
| the feed-forward | 5,268 | `f = 0.3732` after FFONCE | 0.1916 |
| the word level's attention | 1,600 | once a word, `f = 0.379` | 0.0589 |
| **the weights term** | **10,308** | | **0.5208** |

Two upper bounds stand beside it and neither is the value. **0.6259** is what the word level costs if its matrices are
charged at every position - the form this entry carried before the share of that level was corrected. **0.8883** is every
cell at every position, which is what the law priced before any share was read at all.

**The shape says which dimension is expensive.** Attention at both levels is `0.1379 + 0.0589 + 0.0147` = **0.2115** bits a
position, more than the feed-forward's **0.1916** - and attention grows with `d²` while the feed-forward grows with
`FF·d`. `d` is the most expensive dimension this shape has.

The same reading on the compute term: `T = 7,145` MACs a position is the count before FFONCE; after it the feed-forward's
5,120 MACs are paid in 37.322 per cent of the positions - 1,911 - and the rest, 2,025, at every one, so `T = 3,936`.

**What this does not move.** A table's `V` is not read in full every position either: a k-gram table reads one row, `d`
cells, so its read is `d·w·rho·c` a position - 1.2e-4 bits at `d = 3` - and every table decision in this log (the depth,
entry 82; the table's shape, entry 83; the packed form) stands as it was measured. The decisions that move are the ones
whose `V` is read at every position, which is the dense model's weights, and those are decided through `gate`.

**The line a reader of the older entries needs.** Every `V` decision taken before this entry was priced at 8 bits a cell
and nothing else. On this walk that was `8·10,308/1,192,559` = **0.0692** bits a position against **0.5208** now, a factor of **7.53**,
and against the every-position upper bound of 0.8883 a factor of 12.8. So those decisions were priced at less than an
eighth of what the cells cost now. Their storage half is unchanged and their measured numbers are
unchanged: what was missing is the read, and the share.

**The width is a design variable, not a constant.** An `f32` read prices **55.6 bits a cell at this `N` only as a lower
bound**: it takes `f32`'s `rho` to be `f64`'s, and `f32` was measured **slower** on two machines (`DOTHALF` read 0.816 of
the `f64` rate on one). If that 0.816 is per byte, `f32`'s `rho` is `0.473/0.816 = 0.580` and the cell is **66.1**; if it
is per value the price is worse still. `f32`'s own `rho` has not been measured on its own, so the equation prices the
bytes that move and not the conversion instruction, and a narrower weight is a change to be measured rather than a
discount to be taken. The number this record prices with is `f64`'s: **103.2** bits a cell, the one the code takes.

This entry replaces the four-byte, every-position form it carried first, and then its own correction of the read's
share, which charged the word level at every position. No measured number changes here; what changes is
the price those numbers are read through.

## 146 - SHARE is closed: the price went up and the gain sits inside its own sign

`SHARE` was the one decision the read term moved upward. It shares the attention matrices of the two levels: 1,600 cells,
0.0107 bits a position at eight bits a cell and **0.1379** at the price the read now carries (1,600 · 8.617e-5 at
`N = 1,192,559`).

The gain it was waiting on is measured on two seeds: **+0.0064** on seed 11 and **-0.0263** on seed 12, mean **-0.0100**
with a spread of **0.0231**, and the sign is not the same on the two. So the best case for the arm is 0.0100 against a
price of 0.1379 - **14 times** the gain it can have, and more than three spreads from zero.

A price that goes up closes a decision and does not queue it. `SHARE` is **rejected**, and it is closed here rather than
left on a list of things still to measure.

The rule this entry writes down: when a price rises the verdict moves toward refusal. A decision whose cost grew does not
become more interesting, it becomes less affordable, and the gain it would need is larger than the one it was waiting on.

No measured number changes here. The entry reads the two that exist against the price they are paid at now.

## 147 - a checkpoint is read by the tree that wrote it, and nothing else

**The rule.** A checkpoint is a file of numbers whose meaning is the code that wrote it. Loading it into a different tree does not fail loudly: the header carries the alphabet, `d` and `maxlen`, and those can match while the model underneath has moved. So a number read from a checkpoint is a number about *that tree*, and it enters no comparison with a number read from another one.

**The example, measured.** The same checkpoint - 880,000 steps, seed 11, `TIE=0`, `QUANT=0` - read at 200,000 positions:

- on the tree that wrote it: **2.6164**
- on main after the feed-forward moved to the word's last character: **5.2897**

Same file, same text, same block count, and the price nearly doubles. Nothing about the checkpoint changed; the forward that reads it did. The commit that moved it is the one that put the feed-forward at the word's last character: the checkpoint was written by a forward that ran the feed-forward at every character, and main now runs it at 37.322 per cent of them, so the same numbers are being read as a different function. A `FOLD` check on the second tree still returns the same number with the fold on and off (5.2897 both), which is what a tool is supposed to do, and it says nothing about the 2.6164 that the first tree read.

**What follows for every number in this log.** An old number stays as history: it records what a tree read. It is not a reference another tree can be compared against. When an arm is judged, the arm and its baseline are read on one tree, and the tree is named with the number - the commit, or the merge base, not only the seed and the step count.

**The guarantee we do have, and the one we do not.** We do have it inside one run: both sides of a comparison read the same tree by construction, and that is why `ΔH` is the number a verdict rests on. We do not have it across runs on different trees. Two numbers from two trees can differ by more than an arm is worth, and nothing in the file tells a reader which cause they are looking at. So a cross-tree difference is not evidence about an arm until both sides are re-read on one tree; before that it is two readings of two models that happen to share a seed.

## 148 - a distance merged into a word is closed by its own price

**The rule.** `SPACEWORD` folds the space into the word that follows it: the word is cut at the space and the space is a character of it, so the number of words halves and the share of positions at which the word level is read halves with it. The saving is in `V` and it is counted before the arm is run: 10,308 cells do not move, `f` goes from 0.370 to 0.187, and the weights term falls by **0.0462** bits a position.

**The example, measured.** Words `420,885` to `212,324`; `f` `0.370` to `0.187`; the cell count unchanged at `10,308`. The arm costs **+0.3766** bits per position, which is **8.1 times** the saving it was bought with. The verdict is a refusal, and it is the shape of refusal this log records: a saving in the price that costs more in `H` than it returns.

**What follows.** The arm is closed here and not queued. A fold that changes where a word ends changes what the model can see, and the price of a word level read half as often is not a discount on a model that reads words worse.

## 149 - a gain read at the end of a run is a reading of the overfitting

**The rule.** Two numbers read at the end of a walk are not a comparison of two arms; they are a comparison of two arms at whatever point each of them stopped helping. A model that overfits has a best point before the end of its run, and an arm that regularises the walk will look better at the end than it is at the best point. So an arm is priced **at the optimum**, and where the optimum is not known, at three points on the curve with the curve reported.

**The example, measured.** On one slice and one run: the training half falls from **2.3341** at 160,000 steps to **2.2918** at 400,000, while the held-out half rises from **2.4578** to **2.4932**. That is overfitting, not an optimiser that has not converged, and the baseline `2.4932` this log has quoted all night is **0.0354** above the best point measured.

`ca4` read against it: **-0.0776** at 400,000 steps and **-0.0015** at 160,000 (`2.4563` against `2.4578`). 98 per cent of the arm's gain was resistance to the overfitting the baseline was carrying, and the arm's number at the optimum is inside the noise of the ground.

**What follows for every number in this log.** A step count is part of a number, not context around it. A `ΔH` quoted without the point it was read at cannot be compared with another `ΔH`, and an arm whose gain shrinks by two orders of magnitude between two points on one run has not won anything at the point that matters.

## 150 - the arm that resisted the overfitting, closed at the optimum

**The rule.** An arm that regularises a walk is indistinguishable from an arm that improves a model when both are read at the end of a run, because the end of the run is where the baseline is worst. The two are separated at the optimum and nowhere else.

**The example, measured.** `CHARACROSS = 4` on the ground the decision is read on, at the best point of each side:

| seed | `ca4` | base | `ΔH` |
| --- | --- | --- | --- |
| 11 | 2.4563 | 2.4578 | -0.0016 (0.85 sigma) |
| 12 | 2.4882 | 2.4781 | +0.0101 (5.6 sigma) |

At 400,000 steps the same arm read **-0.0776** on seed 11. At the optimum it is **zero on one seed and a loss on the other**. 98 per cent of the gain was resistance to the overfitting the baseline was carrying, and what is left is noise on one seed and damage on the other.

**The second reading, which is the quieter one.** The end-of-run comparison hid the noise as well. The spread between the two seeds is **0.0037** at 400,000 steps and **0.0203** at the optimum, **5.5 times larger**. A difference that looked decisive at the end of a run was, at the point that matters, a difference in how fast the two seeds learned. A measurement that shrinks the noise is not a sharper measurement; it is one that has moved the disagreement somewhere the comparison cannot see it.

**What follows.** An arm is priced at the optimum, on two seeds, with both spreads reported. One seed is not a decision, and a step count at the end of a run is not a point.

## 151 - a gate over the weight: 0.0011 from the record, 0.0151 from the ceiling, and the slope inside it

**The distance.** The count path prices a position at `p ∝ p_net · p_count^λ`. On `book_eval` (1,192,559 positions, `w16ck`, `QUANT=6 ORDERS=4 SLOTSLOG=20`) a fixed λ=0.8 reads **1.9542**, the best fixed λ (0.75) **1.9539**, and the per-position oracle over the eleven weights **1.6651**. The **0.2899** between the best fixed weight and the oracle is the distance §16.6 names as the one a gate would have to earn.

**The oracle is not a target.** It takes the minimum over λ of each position's *realized* bits, so it reads the symbol it is pricing. `E[min] ≤ min E`, and the difference is a selection bonus no causal gate can have even with the true distribution in hand. Part of the 0.2899 is unreachable by construction, and a gate is priced against what is left.

**A gate that reads only the record** (`MIXGATE=1`). At every position it takes the weight whose exponentially weighted realized bits are lowest over a window, prices the position at that weight, and folds the realized bits in afterwards: the decision is made before the symbol is used, and the state is eleven numbers derived from the stream, not stored parameters. Window 256 reads **1.9530**, window 4096 **1.9528**. That is **0.0011 to 0.0014** below the best fixed weight, **0.4 to 0.5 per cent** of the distance. The chosen weight sits at 0.8 for 68 per cent of the positions and 0.7 for 24 per cent at window 4096: it tracks the fixed optimum and moves a little around it.

**The ceiling, and it is leaky on purpose** (`MIXGATE=2`). Positions are put in eleven bins by the log2 of the count the highest order holds for the context, a past-only quantity, and each bin is priced at its own best weight chosen on the same slice. **1.9388**, which is **0.0151** below the best fixed weight, **5.2 per cent** of the distance, and an upper bound with the slice's answer in it rather than a gate.

**The slope is the finding.** The highest-support bin (515,907 positions) reads its best weight at **0.6**, the middle bins at **0.8**, and the low-support bins (26k to 92k positions) at **1.0**. The less the count table has seen a context, the more of the prediction its weight should carry.

**The same slope learned on the training text, and carried to four texts it never saw** (`MIXGATE=3/4`). The table is eleven weights on the same bins, learned on `book_train` (1,137,204 positions) alone, and its whole cost is eleven numbers: at four bits each, **44 bits**.

| text | best fixed | the table | Δ |
| --- | --- | --- | --- |
| Moby Dick (`book_eval`) | 1.9539 | **1.9389** | −0.0150 |
| Anna Karenina | 1.7411 | **1.7315** | −0.0096 |
| War and Peace | 1.7893 | **1.7756** | −0.0137 |
| Wealth of Nations | 1.5273 | 1.5375 | **+0.0102** |
| Descent of Man | 1.7533 | **1.7515** | −0.0018 |

Mean **−0.0060** bits a position over the five, so J falls by about **7,100 bits** on a slice of 1.19M positions against a price of 44. **Wealth of Nations loses 0.0102**: its own optimum is 0.9, and a table that pushes the high-support bins to 0.5 or 0.6 takes weight off the count table on the one text where the count table is the stronger of the two.

**A second axis, priced** (`MIXGATE=5/6`). The same support bins crossed with three buckets of the count mixture's own entropy: **thirty-three numbers**, learned on `book_train` alone and read on the five texts.

| text | best fixed | eleven numbers | **thirty-three numbers** | Δ against best fixed |
| --- | --- | --- | --- | --- |
| Moby Dick (`book_eval`) | 1.9539 | 1.9389 | **1.9349** | −0.0190 |
| Anna Karenina | 1.7411 | 1.7315 | **1.7245** | −0.0166 |
| War and Peace | 1.7893 | 1.7756 | **1.7693** | −0.0200 |
| Wealth of Nations | 1.5273 | 1.5375 | **1.5288** | **−0.0015** |
| Descent of Man | 1.7533 | 1.7515 | **1.7455** | −0.0078 |

Mean **−0.0124** bits a position against the best fixed weight, and **−0.0135** against a fixed weight of 0.85, on all five. The price is 33 numbers at four bits each, **132 bits**, so J falls by about **14,700 bits** on a slice of 1.19M positions. **Wealth of Nations is still a loss, and smaller: 0.0102 became 0.0015.** The structure has more there than the table takes: the best weight per cell chosen on that slice reads **1.5123**, so 0.0165 of it is a transfer failure and not the axis.

**The axis that failed.** The second axis was first the count's edge over the network, and it cannot be learned from the training text: on the text the net has memorized the edge is negative at almost every position, so the buckets above it hold no positions to learn from and the table degenerates. The axis that works is the count table's own entropy, a property of the table and not of the net, and it reads the same on a text the net has never seen.

**What follows.** A gate is not a way to close 0.2899. It is a saving of 0.001 to 0.02 bits a position whose price is tens of bits, and the part that transfers is the slope, not the number: support and the table's entropy are properties of the text, and a table learned on one text reads the same slope on another. The gate's parameters are priced and small; the distance left is dominated by the selection the oracle has and no causal gate can have.

`ORIGIN: src/bin/hier.rs::count_logprobs, MIXGATE=1/2 (commit d365776), 3/4 and 5/6 on the patch that follows.`

## 152 - an expert that forgets: 0.0144 bits a position over five texts, and the first reading of one text was wrong

**The idea.** The count table stores the whole stream and has no way to forget, so an estimate mixes every era the text has been through. The expert here is the same contexts at the same orders with every count multiplied by `rho` each position, applied at the read through the number of steps since it was last touched: one multiply a lookup and no pass over the table. A position is priced `p ∝ p_net · p_count^0.8 · p_forget^u`, with `u = 0.2` learned on `book_train` and then fixed, and `rho = 0.999`.

**The controls.** `rho = 1.0` at `u = 0` reads **1.9542**, the binary mixture exactly, and `rho = 1.0` at `u = 0.2` reads **1.9745**, which is λ=1.0 in entry 151's curve. Two checks, both exact.

**The first reading was wrong.** The first measurement was made on `book_eval` alone, read 0.0055, and was written up as an expert that does not pay. One text is not a result. The same expert at the same weight on the five texts:

| text | `u = 0` | `u = 0.2` | Δ |
| --- | --- | --- | --- |
| Moby Dick (`book_eval`) | 1.9542 | **1.9487** | 0.0055 |
| Anna Karenina | 1.7418 | **1.7307** | 0.0111 |
| War and Peace | 1.7894 | **1.7782** | 0.0112 |
| Wealth of Nations | 1.5334 | **1.5054** | 0.0280 |
| Descent of Man | 1.7580 | **1.7416** | 0.0164 |

Mean **0.0144** bits a position, and every one of the five is positive. The best weight for each text on its own (0.2 to 0.5) is a ceiling and not the result; the result is the column at the weight the training text gave.

**The cost.** `V_B` is two numbers, `rho` and `u`, **16 bits**. `T_B` is 145 reads a position with one multiply each, the same reads the plain table already makes, and `T_couple` is 84 operations. At `c = 2.1e-5` that is **0.0048** a position, so the inequality reads 0.0144 against 0.0048, **3.0×**. Reading the context totals inside the alphabet loop instead of once a position makes it 280 reads and 0.0077, **1.9×**; the hoist is what the patch carries.

**The pattern.** The gain rises with how far the text moves: Wealth of Nations reads 0.0463 at its own best weight against Moby Dick's 0.0055. A table that never forgets mixes every era of a text that changes subject every page, and forgetting is what puts the weight back on the recent one.

**What follows.** Adopted as a measurement key, `MIXFORGET=0` by default, with `u` fixed at the value the training text gave. The weight that wins moves with the text, 0.2 to 0.5, and that is the next axis to price.

`ORIGIN: src/bin/hier.rs::count_logprobs, MIXFORGET/MIXRHO/MIXU.`

## 153 - the weight learned as the stream goes: 0.0066 bits a position over five texts, at 32 bits

**The design, written before the first number.** Six experts on six values of the forgetting weight, `u ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.8}`. Each is its own distribution `p ∝ p_net · p_count^0.8 · p_forget^u`, the prediction is the weighted mixture of the six probabilities, and after each position the weights take the loss update and then the share update, which is the fixed-share rule: the loss update alone cannot recover an expert that was wrong for a while. Four pairs of (learning rate, share rate) were run side by side in the same pass: `(0.05, 1e-4)`, `(0.2, 1e-4)`, `(0.05, 1e-3)`, `(0.2, 1e-3)`.

**Measured on the five texts**, 1,192,559 positions each, the same checkpoint and the same count path:

| text | `u = 0.2` fixed | `u = 0.5` fixed | best fixed | **learned** | Δ against best fixed | Δ against 0.2 |
| --- | --- | --- | --- | --- | --- | --- |
| Moby Dick (`book_eval`) | 1.9487 | 1.9576 | 1.9487 | **1.9412** | 0.0075 | 0.0075 |
| Anna Karenina | 1.7307 | 1.7325 | 1.7289 | **1.7236** | 0.0053 | 0.0071 |
| War and Peace | 1.7782 | 1.7792 | 1.7762 | **1.7704** | 0.0058 | 0.0078 |
| Wealth of Nations | 1.5054 | 1.4871 | 1.4871 | **1.4799** | 0.0072 | 0.0255 |
| Descent of Man | 1.7416 | 1.7358 | 1.7358 | **1.7288** | 0.0070 | 0.0128 |

Mean **0.0066** against the best fixed weight and **0.0121** against 0.2, and every one of the five is positive.

**The learning rate is not a choice made after the result.** `(0.2, 1e-3)` is the best of the four on all five texts, and the two directions hold on all five: `α = 1e-3` beats `1e-4`, and `η = 0.2` beats `0.05`.

**The gain is not the weight being right for the text.** It beats the best fixed weight even on the two texts whose own best weight is 0.5, so what it is buying is the movement with the position and not a better constant.

**The cost.** `V_B` is eight numbers, the six weights and the two rates: **32 bits**. `T_B` is about 24 operations a position, six exponentials for the weights, six products for the mixture and six for the update, so `c·T_B` = 0.0005 bits a position at `c = 2.1e-5`. Against a gain of 0.0066 that is **13×**, and **J falls by about 7,300 bits** on a slice of 1.19M positions.

**A different axis from the thirty-three numbers of entry 151.** That table chooses the weight on the count table, `λ`; this one chooses the weight on the forgetting table, `u`. They are two axes and not one, and putting them together is a third measurement, not an inference from these two.

`ORIGIN: src/bin/hier.rs::count_logprobs, MIXONLINE/MIXETA/MIXALPHA.`

## 154 - the model term is a capacity, not a byte count: `k` and `V` part company, and the depth argmin moves from two to three

**The defects, three of them, and the gate found the last two on a normal run.** First: in one run the symbol `V` printed
**6,680** on the `LOSS` line, where it was the cells, and **4,324** on the `J` line, where it was the bytes. Second: `8V`
then printed two numbers in one run as well, **8,832** on `LOSS` (the cell count times eight, which is a property of the
cells and not of the store) and **0.0** on `J`. Third and worst: on a run with no quantizer the store was **`V 0 bytes`**
while the model carried a thousand cells, so `J store` was `H·N + 0` - a model charged nothing for being written down.
`V` now means **the whole store in bytes**, in every line; the packed part prints as `V packed`; the cells are `k`; the
cells' width count prints as `8k`; and `store_bits_full` adds the fields no quantizer touched at eight bits a cell, so a
run without `QUANT` prices its store. The test `a_store_with_no_quantizer_is_still_a_store` requires a store with no
packed field to be `live` bytes and not zero.

**The guard, and what it does not prove.** The `PROTOCOL|` line scans every `name value` pair across the lines a run prints
and the binary asserts the conflict list is empty; the test `a_symbol_that_prints_two_values_in_one_run_is_a_conflict`
feeds the scan the two lines that carried the first defect and requires it to name `V`. But `L` and `J store` read the
same field by construction, so they agree on every run, **including a run where that field is zero** - and that agreement
was about to be filed as the outside reading proving the inside one. **An equality on a shared zero is worse than a
mismatch, because it closes the check.** The `J` line therefore prints the condition with the equality: `J equals L 1|V
nonzero 1|equality counts 1`, and the equality counts only when `V` is not zero and not a boundary.

**The change, by the user's decision.** `J = H·N + (k/2)·log2(N)`. The old `8V` and the new `(k/2)·log2(N)` are two
estimates of the **same** term - what it costs to describe the model - so they are printed side by side and never added:
adding them charges the model twice. `8V` is not removed from the output; the distance between the two estimates is the
information, not the field. The compute term of entry 145, `c·(T + rho·B)`, is a different charge (what it costs to run
the model, not to write it down) and is not in this term either way.

Number, printed by the run (`book_eval`, `N = 1,192,559`, `ESCAPE=2`, `ORDERS=4`, `ckpt/bw4.bin`, `52f38a2`):

```text
LOSS|H 2.1024|N 1192559|k 6680|k active 5880|cells 40080 bits naive|packed 2820 bytes values 1504 bytes scales|loose 2920 cells 23360 bits|6k 40080|6k active 35280|L 2565173.8 bits|L active 2558233.5 bits|L packed 2541813.8 bits|L per position 2.150983|L active per position 2.145163|mode SPACEWORD=1 ESCAPE=2|LAMORDERS unset (5 ones)|commit 52f38a2|measured
J|H 2.1024|N 1192559|k 6680|log2N 20.1856|V 7244 bytes|V bits 57952|V packed 4324 bytes|8V 57952.0 bits|cap 67420.0 bits|J 2574641.8 bits|J per position 2.158922|J store 2565173.8 bits|J store per position 2.150983|J delta 9468.0 bits|L 2565173.8 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+(k/2)*log2N|measured
PROTOCOL|lines 2|symbols 13|conflicts 0|names |one symbol one value|measured
```

| model term | bits | bits a position | `J` bits | `J` a position |
| --- | --- | --- | --- | --- |
| `8V`, the whole store (7,244 bytes) | 57,952 | 0.048595 | 2,565,173.8 | 2.150983 |
| `8V` on the packed part alone (4,324 bytes) | 34,592 | 0.029004 | 2,541,813.8 | 2.131395 |
| `(k/2)·log2 N`, `k = 6,680` (every cell) | 67,420.0 | 0.056535 | **2,574,641.8** | **2.158922** |
| `(k/2)·log2 N`, `k = 5,880` (the cells the price reads) | 59,345.7 | 0.049763 | 2,566,567.5 | 2.152146 |

**On this store the capacity is the stricter estimate, by 9,468 bits against the whole store** - 0.007939 bits a position -
and by 32,828 bits against the packed part alone. The packed store carries a cell at 5.18 bits (34,592 over 6,680) and the
capacity prices it at 10.09 (67,420 over 6,680), so the six-bit form had made the model look cheaper than the description
it takes to write it down. The two estimates cross over by store shape: the sparse counter pays twelve bytes a cell, 96
bits, and there `8V` is the far larger number.
**The same run with no quantizer** (`QUANT=0`, every other key the same): `k 6680`, `V 6680 bytes`, `V packed 0 bytes`,
`8V 53440.0 bits`, `cap 67420.0 bits`, `J 2574641.8` (2.158922), `J store 2560661.8` (2.147199), delta 13,980.0 bits,
`PROTOCOL|conflicts 0`, `V nonzero 1`. `H` is identical at both (2.1024), so the quantizer moves the store and not the
price here, and the store is priced either way.

**What is in `k`, by name.** `k` is every free parameter of the weight vector: **6,680 cells** = 3,760 cells the six-bit
form carries (2,820 bytes) plus 2,920 cells held in the float form (23,360 bytes). Of those, **800 are dormant** - `pred`
400 and `chan` 400 at `d = 20` - allocated and moved by the optimiser but not read by the price while `JEPA` and `LAMBDA`
are off, which is why `k active` prints 5,880 beside `k`. The table prices both, because a dormant cell is still a free
parameter the description has to name.
**Excluded, and why: the scales.** The packed store holds 188 steps, 1,504 bytes, and they are **not** in `k`. A step is
`high / steps` with `high` the largest magnitude in its own group (`quantize`), so it is a function of the values it
quantizes: given the cells it is already determined, and counting it as a free parameter would charge the same information
twice. It is storage and not a parameter, so `V` carries it and `k` does not.
Nothing else is stored: the store is cells plus scales, 7,244 bytes whole, of which 4,324 are the packed form.

**The decision the new bound flips: entry 82's Law 5 argmin, depth two becomes depth three.** Law 5 chose the depth as the
argmin of `J`, and it read depth two with the table as it stands because the table paid twelve bytes a cell. Re-read under
the capacity, with entry 82's own printed numbers (table bits 330,432 / 5,219,936 / 36,908,096 / 327,581,344; data bits
55,315,539 / 44,972,061 / 37,796,839 / 36,035,883 on the corpus's 23,900,000 characters, `log2 N = 24.511`) and the
table's twelve bytes a cell as `k = table bits / 96`:

| depth | `k` cells | `8V` | `(k/2)·log2 N` | `J` under `8V` | `J` under the capacity |
| --- | --- | --- | --- | --- | --- |
| 1 | 3,442 | 330,432 | 42,183 | 55,645,971 | 55,357,722 |
| 2 | 54,374 | 5,219,936 | 666,371 | 50,191,997 | **45,638,432** |
| 3 | 384,459 | 36,908,096 | 4,711,647 | 74,704,935 | **42,508,486** |
| 4 | 3,412,306 | 327,581,344 | 41,818,671 | 363,617,227 | 77,854,554 |

**The argmin moves from two to three**, and it moves for the reason the entry already gave in another form: the sparse
table's bytes were what made depth three look like a choice. The same re-reading does **not** flip the order decision:
`ORDERS` 4 -> 6 buys 0.0249 bits a position, 29,694 bits, and the counter's cells go from 1,439,148 to 8,926,800 bytes,
which is 11,513,184 to 71,414,400 bits under `8V` and 1,210,421 to 7,508,045 under the capacity - it still loses, by
6,267,929 bits instead of 59,871,521. The order decision stands; the depth decision does not.

**The state law, as it stands after this change.** `beta`, the per-row mean of the argmax walk's step in the semigroup
instrument, is a **diagnostic** and stays out of `J`: it falls as the data grows (0.003458 to 0.000543 at `k = 4` and
0.000228 to 0.000055 at `k = 6` over five prefixes of `big_norm`, 1.2M to 9.07M), so it is a property of how much text was
read and not a quantity the model's cost grows with. What remains of the law is the **bound**: a map on a finite state,
with no forgetting, closes on a short orbit, so the memory a state carries is bounded by the structure of its orbit and not
by the length of the stream - the argmax cycle saturates at 12 and 19 as `N` grows 1.81x and 2.68x. And `J` now carries the
**capacity** bound in place of the storage bound alone, because the bytes of one encoding are not the length of the
description: a store can be larger than its information or a fifth of it, which is exactly what the six-bit form
demonstrated when the packed store read 4,324 bytes and the whole store 7,244 where the description takes 67,420 bits.

`ORIGIN: src/bin/hier.rs::price_stats (the J and PROTOCOL lines), store_bits_full, and protocol_scan.`

## 155 - the store counted from outside the tree, and it agrees to the byte

**Why this exists.** `L` and `J store` read the same field, so their agreement is not evidence about the field: it is one
number compared with itself, and on a run where that field was zero it would have been filed as proof. The store is
therefore counted by a program that never reads a number out of the binary. `tools/verify_store.py` reads the checkpoint off
the disk, parses the header and the doubles itself, solves the shapes from the cell count, and applies the store's own
definition - six bits a packed cell, one 64-bit scale a group, eight bits a cell no quantizer touched:

```text
python3 tools/verify_store.py ckpt/bw4.bin 6 7244
STORE|ckpt/bw4.bin|quant 6|cells 6680|alphabet 28|d 20|ff 20|max word 12|packed cells 3760|groups 188|loose cells 2920|bits 57952|V 7244 bytes|expect 7244|match 1|measured
```

| key | counted from the file | the binary's line |
| --- | --- | --- |
| `QUANT=0` | packed 0, groups 0, loose 6,680, 53,440 bits, **V 6,680 bytes** | `V 6680 bytes`, `8V 53440.0 bits` |
| `QUANT=6` | packed 3,760 cells, 188 groups, loose 2,920, 57,952 bits, **V 7,244 bytes** | `V 7244 bytes`, `V packed 4324 bytes`, `8V 57952.0 bits` |

The packed part on its own is 3,760 cells at six bits = 2,820 bytes plus 188 scales at eight bytes = 1,504, which is the
binary's `V packed 4324`. `k` from the file is **6,680** cells, the binary's `k`. The capacity term computed here,
`(6,680/2)*log2(1,192,559)`, is **67,420.0016** bits, the binary's `67420.0`. The tool exits non-zero on a mismatch: asked for
the packed part as if it were the store, it returns `match 0` and status 1.

**What it proves and what it does not.** It proves the cell count and the store's arithmetic, and that the file on disk
closes at the shape the header implies - a wrong header or a wrong shape does not produce 3,760 and 188. It does **not**
prove the choice of rules: six bits a packed cell, one group a row, a scale at 64 bits are the tree's definitions and the
tool applies them as they are written. A rule that is wrong would be wrong in both places and this check would not see it.

`ORIGIN: src/bin/hier.rs::store_bits_full, and the packing rules in quantize.`

## 156 - the cycle of the model's own state, printed as a diagnostic, and the rule that makes it one

**What is printed.** `LAMBDA=1` walks the state the model induces on itself: the states are the products of the last
`ORDERS` symbol matrices, which is the key the count table already uses (`state_key`); the transition is the table's own
argmax; and from a state the walk takes the row's winner, shifts the window, and the next state is the product of the new
window. `lambda` is the longest cycle over 1,000 sampled states, `log2lambda` is what the state can carry, and
`log2(lambda)/H` is the positions that memory covers.

```text
LAMBDA|orders 4|symbols 1137205|states 20009|starts 1000|distinct cycles 9|lambda 17|log2lambda 4.0875|H 2.1024|positions 1.9442|seconds 0.12|upper bound on the state, not a measure of the model|diagnostic|measured
LAMBDA|orders 6|symbols 1137205|states 140723|starts 1000|distinct cycles 11|lambda 17|log2lambda 4.0875|H 2.0775|positions 1.9675|seconds 0.20|upper bound on the state, not a measure of the model|diagnostic|measured
```

`book_eval`, `N = 1,192,559`, `ESCAPE=2`, `ckpt/bw4.bin`, 1,000 starts. The cost is **0.12 seconds** at `ORDERS=4` and
**0.20** at `ORDERS=6`, over 20,009 and 140,723 states, and the line joins the protocol scan (three lines, 21 symbols, no
conflicts). 1,000 starts is where the number stops moving: on the instrument, 10 starts read 12 to 14, 100 read 15 to 24,
1,000 read 24 to 25 and all 37,659 read 26.

**A cycle needs a deterministic map, and this is the correction that matters.** A stochastic decode has no cycle: the walk
stops at the first repeated state, and a repeat does not make the next step repeat. The first reading of sampling was
`187` against the argmax's `12`, and it was written up as the argmax collapsing the walk by 15x. It is not: `187` is the
longest **gap** between two repeats inside one stochastic trajectory. The correct comparison draws one symbol per state
from its own row once and walks that fixed map: `11 / 45 / 38` at `theta 0` and `46 / 60 / 34` at `theta 3`, against the
argmax's `12` and `26`. **The same range, so the argmax is not the constraint.**

**What is.** A map drawn from the corpus's own statistics gives 11 to 60 where a uniform random map on the same states
gives 702 to 833. **A concentrated table gives short cycles whatever the decode is**, and the concentration is the model
being good at this text. So `lambda` is an upper bound on the state and it is bounded by the model's own quality: no decode
of this table reaches past tens of states, and the only road to a longer cycle is a weaker model, which costs bits.

**The rule, and this is the third time tonight.** `sigma_phi_hat` in `specs/bodies.md` was the first, `beta` the second,
`lambda` the third: **a number that looks like a measurement but moves against quality is a diagnostic, and it does not
enter `J`.** Before any number enters the objective it answers one question: as the model gets better, which way does it
move? `lambda` moves down. So it is a column in the report, it is labelled `diagnostic`, and no arm is aimed at it. An arm
that lengthened the cycle at the cost of `H` would be buying the worse of the two.

**What remains of the fate law**: the bound. A map on a finite state, with no forgetting, closes on an orbit, so the memory
a state carries is bounded by the structure of its orbit - and on this text the bound is the table's concentration, which is
to say the model's own prediction. `beta` and `lambda` are the two readings of that bound and neither is a target.

`ORIGIN: src/bin/hier.rs::state_cycle, called from price_stats.`

## 157 - the point encoding measured: the tables were buying discrimination, and `J` says so

**What was run.** The reference line with `INPUT=point` added, from scratch (`LOAD` unset: `C20` is a walk on the
tables and cannot stand as a starting point for this arm), `SEED=11`, 20 epochs. An epoch is one run of the binary and
one full turn of the words - `STEPS=26541` = `ceil(212324 / 8)` - and the 20 are chained by `RESUME`, so the optimiser,
its step and the text cursor carry across: `SAVE` writes the walk and `<walk>.opt` beside it, and each epoch's line
below is the state after that epoch's turn. The prediction was written into `PREDICTION.md` in the same commit as the
code, before the first step.

**The cells.** `k 6860 -> 6060`. `embed` (28 x 20 = 560) and `pos` (12 x 20 = 240) are not read by the point's row
builder, so they are not sized, not seeded, not saved and not charged; `k active` goes 6460 -> 5660. The lift the point
does read (20 x 4 = 80) was already in `k`. The store goes 54,880 bits to 48,480.

**The price.**

| epoch | `H` |
| --- | --- |
| 1 | 3.6595 |
| 5 | 3.6196 |
| 10 | 3.6125 |
| 15 | 3.6088 |
| 20 | 3.6038 |

`L` is the store measured by compression, the same way the reference's was: `xz -9` on `ckpt/point.bin` (48,504 bytes)
is 46,088 bytes, so `L` is **368,704 bits** against the reference's 417,664 (52,208 bytes of `ckpt/C20.bin`).
`J = H*N + L` is **4,606,769.2** bits against **3,596,506.9**: **worse by 1,010,262.3 bits, 28.1%**. The 800 cells the
arm removes are worth at most `800 * 8 = 6,400` bits; the price it pays is 0.9007 bits a position, 1,059,222 bits on
`H*N`, and the store returns 48,960 of that.

**The prediction, and it was wrong.** The centre written down was `H 2.85` in a range of 2.75 to 2.95; the run read
3.6038. The range did not contain the number and the arm is rejected on it.

**Why, read off the row builder.** `row_of` at `INPUT=point` builds `[a, b, a*a + a*b + b*b, place*a]` and multiplies
it by the learned 20 x 4 lift. The third number is a function of the first two, so the row is a 20-dimensional linear
image of **three** numbers, and the place enters as one direction scaled by `a` - the position inside the word can only
modulate along that one direction. The table it replaces gives the symbol 20 free numbers and the place 20 more. So the
800 cells were not carrying the alphabet's bookkeeping: they were the model's per-symbol and per-place discrimination,
and 4 numbers cannot stand in for 40 at this width. `GRADCHECK` on the point reads 1.357187e-7, the same as before the
tables were dropped, so the derivative is not the explanation and the arm is not a bug.

**What this does not say.** It does not close the geometric direction - it closes this encoding at `D=20`, `MAXLEN=12`
with the place folded into the fourth number. A point that carried the place in its own right, or a lift wide enough to
give the symbol more than three numbers, is a different arm with its own prediction.

`ORIGIN: src/bin/hier.rs::row_of (the two geometric branches), and the arm's own key, `INPUT=point`.`

## 158 - the bits on the triangle with the determinant, and it is a small gain over the point and still a large loss

**What was run.** The reference line with `INPUT=bits`, from scratch, `SEED=11`, 20 epochs chained by `RESUME`
(`STEPS=26541` an epoch, one full turn of 212,324 words at window 8), the same protocol as entry 157.

**The arm.** The first three bits of the symbol are a sign on each of the three vertices of the fundamental triangle
(`1`, `w`, `-1-w` in the lattice's own basis), so they are a point `(a, b)`; the last two are a second vector `(c, e)`;
the fourth number in the row is the determinant `a*e - b*c`, the one coordinate that flips sign when the two sides are
swapped, so it carries the parity the norm cannot. The place is folded in as `place*a`. `bits_point` is one definition
read by the forward and the backward.

**The price.**

| epoch | `H` |
| --- | --- |
| 1 | 3.6957 |
| 8 | 3.5981 |
| 12 | 3.5787 |
| 16 | 3.5791 |
| 20 | 3.5769 |

`k 6060`, the store 48,480 bits. `L` is `xz -9` on `ckpt/bits.bin` (48,504 bytes) = 46,124 bytes = **368,992 bits**.
`J = H*N + L` = **4,575,422.8** bits against the reference's **3,596,506.9**: worse by **978,915.9 bits, 27.2%**. It is
**31,346.4 bits better than the point arm** (4,606,769.2), which is the determinant and the fourth number earning
something and not the encoding closing the gap.

**The prediction, and it was wrong in the size of the gain.** Written down before the first step: `H` in 3.30 to 3.55,
centre 3.42, `J` about 4,391,000 - 795,000 worse than the reference and 215,000 better than the point. The run read
3.5769, outside the range, and the gain over the point is 31,346 bits and not 215,000.

**What it says.** The determinant is real and it is small: four numbers instead of three buys 0.0269 bits a position
and 31,346 bits on the corpus. The tables it replaces are worth 800 cells, 6,400 bits, and they were buying 0.87 bits a
position. So the direction is not a rounding error away - it needs an encoding that carries tens of numbers per symbol
and not four, and the next arm the owner named (the place as a shift, `place mod 3` choosing a direction) is the one that
adds to the fourth number without growing the range.

`ORIGIN: src/bin/hier.rs::bits_point, and the arm's own key, `INPUT=bits`.`

## 159 - the definition of `J` is the user's, and `L` was three different numbers

The definition is `J = H·N + (k/2)·log2(N)`, the one the user set: `H` bits a position, `N` positions,
`k` the live cells, and the second term the capacity it takes to describe `k` free parameters at the
resolution `N` positions can distinguish. This is what the `J` line prints and it is the number a change
is judged on.

Three numbers have worn the letter `L`, and the arm comparisons in entries 157 and 158 were computed on
the third one:

- **`L` printed on the `LOSS` line** is `H·N + 8V`, the description length with the whole store in whole
  bytes. On the reference it is **3,233,753.3** bits.
- **`J` printed on the `J` line** is `H·N + (k/2)·log2(N)`. On the reference it is **3,248,040.8** bits.
- **`L_xz`**, which is what entries 157 and 158 used, is `xz -9` of the checkpoint times eight: **417,664**
  bits for the reference (52,208 bytes of `ckpt/C20.bin`), 368,992 for the bits arm, 368,704 for the point
  arm. It is a hand-run measurement of the file on disk and the binary never prints it.

**The three arms on the user's formula**, from each arm's printed `H` and `k`, `N = 1,175,999` and
`log2(N) = 20.1655`:

| arm | `k` | `H` | `H·N` | `(k/2)·log2(N)` | **`J`** | `L_xz` |
| --- | --- | --- | --- | --- | --- | --- |
| the tables (reference) | 6,860 | 2.7031 | 3,178,842.9 | 69,167.5 | **3,248,010.4** | 417,664 |
| the bits on the triangle | 6,060 | 3.5769 | 4,206,430.8 | 61,101.3 | **4,267,532.2** | 368,992 |
| the point encoding | 6,060 | 3.6038 | 4,238,065.2 | 61,101.3 | **4,299,166.5** | 368,704 |

The bits arm is **31,634.4** bits better than the point arm and **1,019,521.7** worse than the tables. The
point arm is **1,051,156.1** worse than the tables. Entry 157's "worse by 1,010,262.3" and entry 158's
"978,915.9" are the same two comparisons on `L_xz`; the ordering and the verdict do not change, and the
numbers do, because the two definitions charge the model differently: `8V` prices the store at the bytes
it occupies, `(k/2)·log2(N)` prices it at the parameters it can carry.

One thing to keep straight when reading the table against a run: the table evaluates the formula on `H` as
printed, four decimals. The run evaluates it on the unrounded mean, so the reference's printed `J` is
**3,248,040.8** against the table's **3,248,010.4**, a **30.4** bit gap that is the rounding of `H` and not
a difference of definition.

From here, a number quoted from this line says which definition it is on, and an arm comparison publishes
`L_xz` beside `J` rather than instead of it.

## 160 - The counter's store is a hash of the key and not the key, and that is 30 of its 35 bits

**Run line.** The reference line with `MIX=0.8`, `ORDERS=2` and `ORDERS=3`, `STEPS=0`, `LOAD=ckpt/C20.bin`, `COUNTDUMP=/tmp/k{2,3}.bin`, on `01e31e0`. Nothing trained and no seed drawn.

**What is in the file.** `COUNTDUMP` writes twelve bytes an entry: an eight-byte key and a four-byte count. The key is **not** the matrix's state. `state_key` builds a value below `61^4 = 13,845,841`, and the table stores a hash of it mixed with `COUNT_GOLD = 0x9E3779B97F4A7C15`: 5,827 of the 6,387 entries at order 2 are above `2^24`, so no entry's key fits in three bytes. **The sixty-four bits of the hash are what the store pays for, and the count is six of its thirty-five.**

**Measured, `xz -9` on each stream apart and together:**

| | order 2 (6,387) | order 3 (38,105) |
| --- | --- | --- |
| keys | 181,312 bits (28.4 a entry) | 1,135,648 bits (29.8 a entry) |
| counts | 40,384 bits (6.3 a entry) | 223,488 bits (5.9 a entry) |
| counts, entropy | 36,277 bits (5.7 a entry) | 217,571 bits (5.7 a entry) |
| both, `xz -9` | 220,928 bits (34.6 a entry) | 1,358,144 bits (35.6 a entry) |
| **state as the key, counts entropy-coded** | **116,273 bits (18.2 a entry)** | **596,638 bits (15.7 a entry)** |

The last row is the count of the description and not of a file: a set of `n` keys chosen from `61^4` costs `n*log2(61^4/n) + n*log2(e)`, and the counts cost their own entropy. A range coder over sorted keys approaches it.

**The counter alone, from the `COUNT` line of the same runs:** `2.7567` bits a position at order 2 and `2.3111` at order 3. Against the network's `2.7031`, order 3 saves `(2.7031 - 2.3111) * 1,175,999 = 460,992` bits and costs `596,638`, so it loses `135,646` bits on this corpus and breaks even at `1,522,036` positions, `1.29x` the corpus - against `2.95x` when the store was priced as the twelve-byte dump (`1,358,144` bits compressed, `460,992` bits saved).

**What this does not say.** It does not say the counter wins: it says the price that decided against it was a price for a hash, and the real one is a third of it. The change it names - the state stored as the key, collisions resolved by probing on a state that is unique per context - is not in this commit.

`ORIGIN: src/bin/hier.rs::state_key and CountTable::dump (the key the table builds and the twelve bytes it writes).`

## 161 - `CONV=3` on two seeds: 0.0694 and 0.0865 bits a position, for 180 cells

**Run line.** The reference line, from scratch, 20 epochs chained by `RESUME`, `STEPS=26541` an epoch, `SEED=11` and `SEED=22`, once with `CONV=3` and once with `CONV=0`. Everything else identical, on `01e31e0`.

| epoch | seed 11 `CONV=3` | seed 11 `CONV=0` | seed 22 `CONV=3` | seed 22 `CONV=0` |
| --- | --- | --- | --- | --- |
| 1 | 3.0395 | 3.0803 | 3.0518 | 3.0863 |
| 5 | 2.8690 | 2.9410 | 2.8633 | 2.9766 |
| 10 | 2.8216 | 2.9015 | 2.8145 | 2.8942 |
| 15 | 2.8030 | 2.8804 | 2.7869 | 2.8796 |
| 20 | **2.7938** | **2.8632** | **2.7779** | **2.8644** |

**The gap is 0.0694 on seed 11 and 0.0865 on seed 22** - and the seed ladder's own range at 20 epochs is 0.026, so the gap is 2.7 to 3.3 times the noise it has to clear. This is the first arm tonight that clears it on a second seed.

**The price.** `CONFIG` reads `k 6780` with `CONV=3` and `k 6600` with `CONV=0`: the convolution is three matrices of `d*3` taps, 180 cells. At `(k/2)*log2(N)` that is 1,815 bits, and at `8V` it is 1,440. The gain is 81,614 bits on seed 11 and 101,724 on seed 22, so the arm pays for itself 45 to 71 times over: `+79,799` and `+99,909` bits of `J` on the capacity term, `+80,174` and `+100,284` on `8V`.

**What this does not say.** It does not say the reference is 2.7031. The ladder says the protocol reaches 2.78 to 2.79 at 20 epochs and the checkpoint reads 2.7031, so the absolute number is still the open question of the seed ladder; what is measured here is a difference between two runs of one tree, and a difference does not inherit that.

`ORIGIN: src/bin/hier.rs::convolve_flat (the taps CONV sizes), and the run line above.`

## 162 - the model term is 8V, the mix wins on two seeds, and the data line rises instead of falling

**The pricing changed and it is the user's.** `J = H*N + 8V`, with `V` the store in bytes and `8V` eight bits a cell;
`(k/2)*log2(N)` stays printed beside it and never added. On the reference at `k 6780` the model term falls from 68,361
to 54,240 bits. Every arm re-priced:

| arm | `dJ` on `8V` | `dJ` on the capacity | verdict |
| --- | --- | --- | --- |
| `CONV=3`, seed 11 | -80,174 | -79,799 | same, stronger |
| `CONV=3`, seed 22 | -100,284 | -99,909 | same, stronger |
| mix order 2, `C20` | -4,764 | +8,539 | **flips to a win** |
| mix order 3, `C20` | +44,239 | +123,602 | a loss, smaller |
| mix order 2, `u8` store | +24,989 | +38,291 | a loss |
| mix order 3, `u8` store | +192,650 | +272,013 | a loss |

**The mix at order 2 on three networks**, `ORDERS=2`, the lambda curve on each network's own `LOAD`, `book_eval_clean`:

| network | alone | best | lambda | gain | counter `8V` | net |
| --- | --- | --- | --- | --- | --- | --- |
| `s11` (seed 11, epoch 28) | 2.7817 | 2.6908 | 0.3 | 106,898 | 51,096 | **+55,802** |
| `s33` (seed 33, epoch 20) | 2.7680 | 2.6872 | 0.3 | 95,021 | 51,096 | **+43,925** |
| `C20` (the reference) | 2.7031 | 2.6556 | 0.2 | 55,860 | 51,096 | +4,764 |

The two networks the protocol actually produces give 43,925 and 55,802 bits, against a seed range of 0.026 bits a
position (30,576 bits): **1.4 and 1.8 times the noise**. The 4,764 was `C20`'s, and `C20` is 0.065 to 0.077 better than
the protocol reaches - so the marginal number was the reference's, not the mix's. The best lambda moves to 0.3 on the
weaker networks: a mixture carries more weight when the network carries less.

**The data line, and it goes the wrong way.** The reference line, `SEED=11`, 20 epochs, on `curve_train_3.23m` (which is
`book_train` followed by an `enwiki` prefix): `H 2.8702` against `2.7938` on `book_train` alone. `J` on `8V` rises
**89,846 bits** when `N` grows 2.8x. The corpora are interleaved, so the added 2.1M characters are Wikipedia and the
eval is a book: the model is pulled off the eval's distribution, and the leak is identical in all three (331 windows of
293,988, 0.1126%). **The mix cannot win by adding Wikipedia**; it needs more of the same distribution, and no larger
book corpus exists here. That is the honest state of it: a small win at order 2 and a loss at order 3.

`ORIGIN: src/bin/hier.rs::price_stats (the J line), CountTable, and the run lines above.`

## 163 - the cells that save less than they cost, and there are almost none

**Run line.** The reference line with `FROZENCOUNTER=1`, `LOAD=ckpt/C20.bin`, `ORDERS=2` at `MIX=0.2` and `ORDERS=3`
at `MIX=0.5`, `COUNTCUT` at 5, 10.083, 20 and 30, on `01e31e0`. No training and no seed drawn.

**The rule.** `FROZENCOUNTER=1` walks the training stream once, closes the table, and prices the eval without counting
it, which is the only place a cell's count and its context's `n` are both final before the price reads them. A cell seen
`c` times in a context seen `n` times contributes `c*log2(n/c)` bits to that context's own entropy; `COUNTCUT` zeroes
every cell whose contribution is below the threshold, leaving the key in place so probing is untouched and the symbol
falls back to the escape.

| order | threshold | cells zeroed | `dH` | `H*N` cost | `k` saved at `8V` | net |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 10.083 | 407 | +0.0016 | 1,882 | 3,256 | **+1,374** |
| 3 | 5 | 3,400 | +0.0358 | 42,101 | 27,200 | -14,901 |
| 3 | 10.083 | 6,388 | +0.0468 | 55,037 | 51,104 | **-3,933** |
| 3 | 20 | 9,463 | +0.0665 | 78,204 | 75,704 | -2,500 |
| 3 | 30 | 11,399 | +0.1005 | 118,188 | 91,192 | -26,996 |

**What it says.** At eight bits a cell, a cell that is used once in a large context already pays for itself, so the
ceiling of 91,725 bits this log estimated from the low-count cells is not there: those cells do save more than eight
bits each, and the ones that are cut show up in `H` larger than what they return in `k`. The best point is the threshold
the user named, at order 2, for **1,374 bits** - four hundredths of a percent of `J`, which is not a decision. Order 3
loses at every threshold tried.

**The conclusion, recorded as the user asked.** Pruning is not a free win at this scale: it stays a recorded option at
order 2 worth 1,374 bits, and it is in no decision. The lever that is nearly exhausted is fewer variables - at eight bits
a cell there is nothing left to cut - while the expensive term is `H*N`, so the work has to come down on `H` and not on
`k`.

**One thing the code does not do yet.** A cut cell keeps its key and loses its count, so `COUNT` still counts it and the
`k` saving is only realised when the dump skips zero entries - one line in `CountTable::dump`, left out so the number
above is about the decision and not about the storage.

**The number on this entry.** The executor wrote this as entry 163, and it carries 163 here: the log now runs 160 (the
counter's store), 161 (`CONV=3` on two seeds), 162 (the `8V` repricing), 163 (this entry) and 164 (the 28,046
correction), so the executor's series and this tree's numbering read the same.

`ORIGIN: src/bin/hier.rs::CountTable::prune, and the `FROZENCOUNTER` branch of `forward_mixed`.`

## 164 - the 28,046 bits is the price of normalising every row, and the number it was measured against is the wrong quantiser

**The record's two objects, as stated.** The table is the weight vector, `n = 11,108`; the 64 levels are the 6-bit
quantisation alphabet; `H = 63,935` bits is 5.7558 bits a weight; and 35,889 is `n*log2(k*sigma/Delta)` with
`k = sqrt(2*pi*e)` and one sigma for the whole table. The gap is 28,046 bits.

**Three mechanisms were tried and all three are dead.**

- **The tail.** Dead by the sign: at a matched variance a heavy tail lowers the entropy, so it makes a Gaussian formula
  overcharge and cannot produce a deficit.
- **The spread of the coding error.** 303 bits at the cell level and 1,890 at the row level, on the checkpoint's own
  weights, against 28,046. Fifteen to ninety times too small.
- **The spread between the fields.** `sum_f n_f*log2(sigma_f/sigma)` over the 28 fields is **-4,074 bits**: the single
  global sigma *overcharges* the table, so this mechanism has the wrong sign too.

**The 381 times figure is not the quantity.** It is the spread of the quantiles of the weight distribution - the
narrowest and widest equal-count bin of the whole vector - and it measures the shape of the distribution, not the
coding error, whose spread inside the real levels is 2.3 times. It must not be re-used as if it were the gap's cause.

**What does close it: the two numbers price two different quantisers.** Measured on `ckpt/C20.bin`, the entropy of the
level index of the same weights under two steps:

| step | bits a weight | over 11,108 |
| --- | --- | --- |
| one step over the table's whole range | 3.058708 | 33,976.1 |
| one step per row of 20 cells | 5.801850 | 64,446.9 |

Those are the record's two numbers to 5% and 0.8%. So the 28,046 is `11,108 * (5.80 - 3.06) = 30,471` on this table:
**the price of normalising every row.** A per-row step divides each row by its own range, which removes the scale and
leaves the index nearly uniform over 64 levels - 5.8 bits - while one step for the whole table puts everything into 35
levels and costs 3.06.

*The arithmetic, from the executor's exact figures on the 6,860 weights of `ckpt/C20.bin`, six decimals:*
`5.801850 - 3.058708 = 2.743142`, and over `n = 11,108` that is `64,446.9 - 33,976.1 = 30,470.8`, so the difference is
**30,471** bits. The first draft of this entry quoted 30,450, twenty-one bits lower, and that was a slip from
multiplying a rounded 2.74; the number the figures give is 30,471 and the conclusion does not move - the 28,046 is still
the per-row step and 35,889 is still the wrong quantiser.

**Which `n` each figure is on, so a later reader does not have to guess.** The two per-weight figures are measured on the
checkpoint's own **6,860** weights, and `n = 11,108` is the record's table; the difference scales with the `n` it is
applied to, so on `n = 6,860` the same 2.743142 bits a weight is **18,818** bits. The record's 35,889 and the 30,471
beside it are both on 11,108.

**The correction to the record is therefore the other way round.** 28,046 is not a gap to explain: it is information
the store really carries, and **35,889 is the number that is wrong**, because it prices a quantiser the store does not
use. The store's own price is the per-row entropy plus the scales it needs to be read - `63,935 + 188*64 = 75,967` bits -
and that is the number to carry.

**`8V` is untouched by this.** It is the shipped file's size in bytes, and the store is what it is; what was wrong is
the analysis that priced the table at 35,889 bits, not the objective and not the file.

`ORIGIN: ckpt/C20.bin read directly, and src/bin/hier.rs::quantize (the step is per row).`

**The number on this entry.** The executor wrote it as 164, after 160 to 163 in its own log, and 164 is the number it carries here: the two entries this tree was missing - the counter's 64-bit hash as 160 and `CONV=3` on two seeds as 161 - are in the log before it, so the executor's series and this log now read the same.
