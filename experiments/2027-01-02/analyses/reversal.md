# Reading the input backwards: the gap, and what in it is direction

**Regime, on the same line as the numbers: one checkpoint, `corpus/ckpt-a.txt` at step 1350, held `corpus/held.txt`,
100000 bytes, 1975 lines, `N 799744`, forward baseline `H 0.381986`.** Reversal is **within lines**; line order is
kept. Reversing the whole file would reverse document order as well and confound direction with order.

Artifact: `./target/release/transformer` with `LOAD=corpus/ckpt-a.txt EVAL=<corpus>`; the two corpora are built by
reversing each line of `corpus/held.txt`, one by characters and one by word order.

## Why the question has an answer at all

Reversing a string is a bijection, so the corpus carries the same information either way, and for an ideal model the
chain rule telescopes to the same total length regardless of the order the factorization is taken in. Any difference
in `H` between directions is therefore a property of the model and not of the data. A length that changes under a
bijection is a length of a particular directed approximation, not of the information.

## Two reversals, because the first one mixes two things

**Character reversal reverses every word too**, so the model faces spellings it has never seen as well as a reversed
direction. That gap cannot be read as direction-specificity. The second arm keeps every word intact and reverses
only the order of the words within the line, with the separators kept in place so the file is byte-identical in
length to the original.

    arm                                      H          gap against forward   what it moves
    forward held text (baseline)             0.381986   -                      -
    word order reversed within lines         0.442009   +0.060023              direction only
    characters reversed within lines         0.724683   +0.342697              direction and spelling

**The decomposition, derived rather than measured as a third run** (it is the difference of the two gaps above):

    direction component        +0.060023 bits a bit
    lexicon and spelling       +0.282674 bits a bit   (derived: 0.342697 - 0.060023)

**So the model's knowledge is mostly direction-neutral.** Reading the same words in the opposite order costs
`0.060023` bits a bit, about 16 percent of the forward price; the rest of the large first gap was spelling, which is
what a model trained on English pays when the words are reversed inside themselves. The first number, read alone,
would have supported the opposite conclusion.

**The expectation this corrects.** The prediction before the measurement was that reversed text would be harder, and
it is - but the size of the first gap was mostly an artefact of the reversal operation rather than evidence about
direction. Arm 2 as first run is a lower bound on the model's direction-specificity only if spelling were free; it
is not, which is why the second arm was needed.

## The third arm: adjacency destroyed

The word-order arm preserves adjacency - every adjacent pair survives, reversed - so its gap already includes the
cost of unseen reversed bigrams. The arm that removes adjacency altogether shuffles the words within each line, same
words, same byte count, same 1975 lines, seed 20270102:

    arm                                      H          gap against forward   what it moves
    forward held text (baseline)             0.381986   -                      -
    word order reversed within lines         0.442009   +0.060023              direction and adjacency
    word order shuffled within lines         0.448030   +0.066044              adjacency alone

**The decomposition, both components derived on the same line as the numbers:**

    adjacency        +0.066044 bits a bit   (derived: shuffled - forward)
    direction        -0.006021 bits a bit   (derived: reversed - shuffled)

**The model is close to a bag of words.** Shuffling costs 0.066044 bits a bit; reversing, which keeps every adjacent
pair, costs 0.006021 *less* than shuffling. So adjacency - local pairs and whatever syntax survives a reversal - is
worth about six thousandths of a bit a bit, and the direction of the text on its own is worth nothing measurable
once adjacency is gone: the sign is negative, because reversed text still carries its pairs.

**This is a statement about this model at `D=64`, 2 layers, `ctx=64`, on this checkpoint - not about English.** A
deeper stack or a wider context could use order the model here cannot.

## What is not measured

- **The shuffle arm has one seed** (20270102) and one shuffle per line; a different shuffle would move the number
  by the variance of the word-order effect, which is not measured here.
- **Arm 1 is not run**: retraining on reversed text at the same budget (3 x 450 steps, the checkpoint's own
  configuration) and measuring on reversed held text. That arm says how much of the corpus's learnable structure is
  direction-dependent, which is a different question from how much of this model's knowledge is.
- One checkpoint, one corpus, one direction of the bijection.
- The word-order arm keeps punctuation attached to its word, so a reversed line begins with whatever word ended the
  forward line, punctuation included. That is a property of the arm and not of English.
