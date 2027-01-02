# Domain transfer in bits (local implementation)

J = N*H + 8*V + log2(M), as LAWS.md line 1 states it, priced by a local numpy implementation.
No repo binary is used. M = 2 (binary output alphabet), so log2 M = 1 bit. N = 64,000 held-out
output bits, identical for every domain.

## The headline

Transfer only shows up in J when the second domain is expressible as a small edit to the first.
Full fine-tuning pays the trunk again, because J charges 8 bits per parameter every time, so
re-specifying the trunk costs the full 10,000 bits no matter how good the starting point was.
The question is therefore not "does training on A help training on B" but "is the new domain a
small edit to the old one", and J answers it directly.

All sub-law figures below are upper bounds on the sub-law: the adaptor corrects the recurrent
matrix only, with the input map, bias and output map frozen. A wider adaptor would lower them.

## Model and domains

RNN cell, h=32, V=1,250 params (4h + h^2 + h + 2h + 2). Reads k bit-pairs of (a,b) LSB-first,
emits one output bit per step, so the carry state is the only memory. inner>1 applies the same
cell `inner` times per position, which changes the number of sequential steps without changing V.

Base domain A: add mod 2^8, 6 seeds, every seed exact (100.000% of bits on 8,000 disjoint held-out
pairs). Targets: add mod 2^9 and mod 2^10 (same structure, new parameter); xor (no carry state);
sub mod 2^8 (borrow state); mult mod 2^8 (accumulation). 4 seeds per target condition.

## Transfer, in bits (means over seeds)

    target          J scratch   J fine-tune   best sub-law J   rank   dJ         exact
    add mod 2^9     10,002.2    10,001.1      3.4              0      -9,998.8   yes
    add mod 2^10    10,001.8    10,001.0      3.4              0      -9,998.4   yes
    xor 8-bit       10,001.3    10,001.2      516.9            1      -9,484.4   yes
    sub mod 2^8     10,002.0    10,012.0      4,678.4          8      -5,323.6   yes
    mult mod 2^8    36,617.9    36,042.6      127,386.8        8      +90,768.9  no (0.640 bit acc)

dJ = best sub-law minus from-scratch. Sub-law = frozen A plus a rank-r correction to the recurrent
matrix (V_sub = 64r params); rank 0 is the A model unchanged. Exact rows have zero seed spread to
five decimals.

A new parameter is free: the A model, not one weight changed, run one step longer, computes
add mod 2^9 and mod 2^10 exactly, for 3.4 bits (1 alphabet bit + 2.4 bits of data code) against
10,002 for a fresh law.

A new rule is a gradient, not a category: xor 64 new params (512 bits), subtraction 512 new params
(4,096 bits), multiplication nothing works. A "new rule" can be defined operationally as a target
whose cheapest add-on costs at least as much as a fresh law. In this family that line sits between
4,096 and 16,384 bits of sub-law, between one third and 1.3x the base model's own 10,000 bits.

## Steps versus J (complete grid, 48 records)

    h    steps    V      J          range of J across 8..64 steps
    16   8..64    370    2,961.5    1.7 bits
    32   8..64    1,250  10,001.1   0.9 bits
    64   8..64    4,546  36,369.1   0.6 bits

All exact. J is set by V, not by steps: 2,961 at h=16, 10,002 at h=32, 36,370 at h=64. An 8x
change in sequential steps moves J by at most 1.7 bits. There is no exact solution below the
task's serial depth of k=8, so a step penalty never bites. Step count is consistent with J here,
not a proxy for it.


## Check -> classify -> search (classify.py, results/C.jsonl)

The rank search above finds the cheapest *parameter* edit. A check plus a stated rule decides the
same question without searching. Measured on the same five targets, 4 seeds each, all numbers
priced the same way.

    target     check (1 fwd pass)   classification from the error pattern        named sub-law          V     bits    exact
    add 2^9    exact                not needed                                    none                   0     3.4     yes
    add 2^10   exact                not needed                                    none                   0     3.4     yes
    xor 8      0.624 bit acc        position-local: H(bit|a_i,b_i)=0.000         4-entry table          4     33.0    yes
    sub 8      0.563 bit acc        borrow machine: carry 0.557, borrow 1.000     negate operand +       0     3.8     yes
                                                                                 carry-in 1
    mult 8     0.444 bit acc        local no, carry 0.450, borrow 0.497           none named             -     -       no
    and 8      0.438 bit acc        position-local: H(bit|a_i,b_i)=0.000         4-entry table          4     33.0    yes  (control)

Compute: check 0.017 s and 0 training iterations, classify 0.001 s and 0 iterations, rank search
18,000 iterations and 21 s per seed. Check+classify solved 4 of 5 in 0.02 s and at most 33 bits;
the search spent 21 s to return 516.9 bits (xor) and 4,678.4 bits (sub), and both fail on mult.

Two findings that matter more than the table.

1. J has no term for the encoder. The sub-law for subtraction is a zero-parameter re-encoding
   (negate the second operand, inject carry-in 1) and scores 3.8 bits, indistinguishable from the
   identity transfer's 3.4. Under this law "same rule" and "a different rule expressible as a
   re-encoding" are the same measurement, because the program that describes the re-encoding is a
   few bits J never charges.
2. The search's 512 and 4,096-bit answers were not merely narrow, they were answers from the wrong
   space. It searched parameter edits only. The right edit for subtraction was an input
   re-encoding with zero parameters, and for xor a 4-entry table 16x smaller than the rank-1
   adaptor.

Limit of the procedure: the rule vocabulary (position-local, carry machine, borrow machine) was
authored in advance. Each rule is stated as a property of the bits, never as a target name, but
the vocabulary is a decision procedure over a fixed list, not a discovery procedure. Outside the
list (mult) it names nothing. The check is also only a same-rule test if the base model is
converged on its own domain: here every base model was exact on its own domain, so the check is
clean, but an undertrained base would fail the check and be classified, conflating "different
rule" with "needs training".


## General grammar search (grammar.py, results/G.json)

The three-rule list is replaced by a program space. A program is (f, g, s0): a 1-bit state
machine over the input bits, s' = f(a_i,b_i,s), o_i = g(a_i,b_i,s), s starting at s0, with f and g
ranging over all boolean functions of three variables. 256 x 256 x 2 = 131,072 programs, enumerated
exhaustively, same enumeration for every target, nothing named, held-out data used for scoring.

    target    programs exact on train / held-out / full grid    cheapest program                        bits   J
    add 2^9   2 / 2 / 2    s' = bs^as^ab (majority), o = a^b^s, s0=0                                   25     26
    add 2^10  2 / 2 / 2    identical program to add 2^9                                                 25     26
    xor 8     992 / 992 / 992   s' = 0, o = a^b, s0=0  (the four-entry table, state-free)               13     14
    sub 8     2 / 2 / 2    s' = s^b^bs^as^ab (borrow), o = a^b^s, s0=0                                31     32
                           second cheapest: s' = majority(a,~b,s), o = 1^a^b^s, s0=1  = a + ~b + 1      34     35
    and 8     992 / 992 / 992   s' = 0, o = ab, s0=0                                                  10     11
    mult 8    0 / 0 / 0    none: 1 bit of state cannot express it                                      -      -

Cost of the search: 131,072 programs enumerated, 32 survive the position-0 filter, 8,192 fully
scored, 0.42 to 0.60 s per target (3.55 s where 992 programs get full-grid verification), against
0.02 s and 0 training iterations for the fixed list. No program exact on the training sample was
wrong on held-out, and every held-out-exact program is also exact on the full input grid.

Pricing convention (stated because the law has no encoder term): a boolean function costs 3 bits of
length plus 3 bits per monomial of its algebraic normal form over {a,b,s,ab,as,bs,abs,1}; a program
costs f + g + 1 bit for s0. Alternatives: a flat truth-table code costs 17 bits for every program
and removes any preference among programs; the earlier 8-bits-per-parameter convention priced the
xor table at 32 bits. The ordering of programs is stable across conventions, the absolute numbers
are not.

What this does to the framework. Once the encoder is priced, the program is the cheapest
description of the domain by two to three orders of magnitude: 11 to 32 bits against 10,003 for the
trained network, for the same held-out data. So J applied to networks measures the network, not the
rule, and the earlier transfer numbers are network-level numbers. Rule-level transfer is exact and
free: the search recovers the identical 25-bit program for add mod 2^8, 2^9 and 2^10.

Remaining limit: state width. Multiplication needs more than one bit of state, and the space
returns zero exact programs out of 131,072, so the failure is now a measured structural limit
rather than a missing name. Extending to two bits of state is 4.3e9 programs, which at the measured
rate is about 73 hours (derived, not measured), so exhaustive enumeration does not survive one more
state bit.


## Seed -> discover -> remove seeds (loop.py, analyse.py, results/L.json)

Protocol: seed the search with three rule programs (xor 13 bits, and 10, add 25 = 48 bits), run a
12-domain sequence letting the prior update from each discovery, then strip the seeds and re-run.
Prior = the enumeration order, either similarity-first (agreement with the found set on (f,g,s0),
then ANF cost) or cost-first (ANF cost, then similarity). Space unchanged, 131,072 programs.

Candidates examined, in sequence order (m; lower is better):

    domain   note                         A seeds   B no seeds   fixed order   random-order exp.
    add8     anchor                              3       28,301        22,228            43,691
    add9     same program as add8                 3            1        22,228            43,691
    add10    same program as add8                 3            1        22,228            43,691
    xor8     seed rule                            2            2            41               132
    and8     seed rule                            1            8           129               132
    or8      new, state-free shape               104          104           169               132
    nand8    new, state-free shape                25           25            43               132
    sub8     new, stateful shape               1,494        1,249        73,005            43,691
    add11    TAIL, same program as add8            5            5        22,228            43,691
    nor8     TAIL, new, state-free               154          146             3               132
    sub9     TAIL, same program as sub8            6            6        73,005            43,691
    xnor8    TAIL, new, state-free                80           80           131               132

Seeds are removable. Phase A and phase B differ only on the first domain (3 vs 28,301). Everywhere
else the two agree to within a few candidates (and on 7 of 12 domains exactly), so after the anchor
the loop is running on its own discoveries, not on the seeds. The anchor is a cold start by
definition: with nothing in the reference set the prior degenerates to cost-first.

Post-removal vs from scratch: not equal, so something was absorbed. add9 is found at candidate 1
against 22,228 from scratch, sub8 at 1,249 against 73,005, xor at 2 against 41 (fixed order) or 132
(random-order expectation). The advantage carries to the tail, which was never used to build the
prior: 26.5 bits saved there, identical with and without seeds.

Where the saving comes from (phase B, vs random-order expectation, 75.9 bits over 12 domains):
identical program already seen 56.8 bits over 4 domains; new program sharing at least two of
(f,g,s0) with a previous one 18.5 bits over 7 domains; nothing shared 0.6 bits. So 75% of the
improvement is recurrence of an identical program, which is lookup, not generalisation. The
generalising part is 19.2 bits.

Does the prior pay for itself? Ordering rule priced at 48 bits (six fields at 8 bits: sort key,
tie-break, three components, reference set). Phase B saves 75.9 bits, so it pays, break-even 7.6
domains against a 12-domain sequence. On generalisation alone it saves 19.2 bits, so it does not
pay, and its break-even there is about 20 domains, longer than the sequence. With seeds the prior
costs 96 bits, saves 88.6, and its break-even is 13.0 domains, just past the end of the sequence,
so a worse J than from-scratch inside 12 domains is the expected result, not a failure.

The description-length-first ordering specified first is a bad prior here: it saves 12.3 bits
in-sequence and loses 3.2 on the tail (phase A), because a rule costing 25 to 31 bits sits behind
14,000 to 53,000 cheaper non-answers. Similarity-first is the version that works, and the tie-break
is what carries the transfer, not the cost key.

Scale: the whole learning effect lives inside a log2(131,072) = 17-bit-per-domain budget, against
10 to 31 bits for a program's own description and 10,003 bits for the trained network. The loop
does learn, but what it learns to save is search-order bits, which are the smallest term in the
accounting.


## Three enumeration orders on the same streams (orders.py, results/O.json)

45 domains, three stated mixes, 5-domain held-out tail each, same space. Candidates examined per
domain, geometric mean, by MEASURED class:

    class         n    A vars-first   B similarity-first   C cost-first   F lexicographic
    recognition  17         6,081                 3           3,770          2,649
    near         14         7,023             1,663           6,374          2,020
    unrelated    14        56,011            35,969          53,936         33,451
    total bits              613.4             385.8           599.0          557.4
    J = program + search   1,792.4           1,576.8         1,778.0        1,904.4

A loses to B on 33 of 45 domains, wins on 12, and picks the same program on 41 of 45. A-B is
+227.6 bits of search and +215.6 bits of J over the 45 domains. The gap survives the held-out
tail: A-B is +5.12 bits/domain in-sequence and +4.92 on the tail. A is also worse than the plain
lexicographic order on every class, so the variable key does not beat no key at all.

Why the variable key fails here, in one number: only 512 of the 131,072 programs use at most two
variables (f and g both avoid the state bit: 16 x 16 x 2), so 130,560 programs, 99.6% of the space,
sit in the single vars=3 block. Inside that block the bit-cost key runs again, which recreates
exactly the cheap prefix the key was meant to avoid: a cost-25 stateful rule lands about 28,000
deep. The coarse key does not remove the tie, it concentrates it into one block.

A is cheaper to describe (three keys, no memory, ~24 bits against B's ~48 plus the reference set,
whose contents are already paid as answers). That narrows B's lead by 24 bits and does not change
the ranking.

Where A and B pick different programs, 4 of 45 domains, A finds a cheaper program twice (25 bits
against 34, and 34 against 37), which is a different result rather than a cheaper route to the same
one. Pricing the program into J recovers 6.0 and 2.4 bits on those two domains and loses 4.9 and
5.3 on the other two, a net 1.8 bits, so it does not close the gap.

False recognition, counted as domains where an order does worse than the plain lexicographic order:
A 38/45 (84%, 882,415 extra candidates), B 14/45 (31%, 382,946 extra), C 31/45 (69%, 738,612 extra).
The worst single case is the same domain for all three (a near-rule domain found at candidate 3
lexicographically, 236 under B, 483 under A, 1,398 under C).

Note on the step key: in this space every program is one transition per bit, so the step count is
constant and order A reduces to (variables, bit cost). The user's step key has nothing to act on
here; it would act in a space where programs differ in sequential depth.


## Variables versus bits on the objective (57 domains)

For every domain, all exact programs enumerated, then two rankings compared: fewest variables and
fewest bits. Variables = variables appearing in the ANF of f or g, out of {a,b,s}.

The fewest-variable program is also the cheapest program in 57 of 57 domains. Zero disagreements.

Where both a state-free (vars<=2) and a stateful (vars=3) exact program exist, 16 of 57 domains,
the pair is:

    domain              state-free   stateful   gap
    mostly-repeats/i6        10          13      -3
    mostly-near/i9           19          22      -3
    xor8                     13          16      -3
    and8                     10          13      -3
    or8                      16          19      -3
    nand8                    13          16      -3
    nor8                     19          22      -3
    xnor8                    16          19      -3
    (and 8 more, all identical in shape)

The direction is systematic and it is one way: the state-free formulation is cheaper by exactly 3
bits in all 16, and there is no domain where a stateful program beats a state-free one. The other
41 domains have no state-free exact program at all, so the rule genuinely needs the state bit.

The reason is the encoding, not a deep property of the domains. Cost is
3 + 3|ANF(f)| + 3 + 3|ANF(g)| + 1, and a variable can only appear inside a monomial, so dropping a
variable removes at least one monomial, which is 3 bits. In all 16 mixed domains it removes exactly
one. Fewest variables and fewest bits are therefore not independent criteria in this space; they are
the same key up to a constant. That is also why order A (variables first) and order C (bits first)
landed within 0.3 bits per domain of each other.

The user's first claim is confirmed: the fewest-variable formulation wins in every case here. His
second claim, that finding it is the hard part, is confirmed by the search numbers: the same
program is found at candidate 3 under the similarity prior and at 96,000 under a fixed order.

The step-versus-variables trap cannot be tested in this space. Every program here is one transition
per bit, so the step count is 1 for all 131,072 programs and the trap has nothing to act on. Testing
it needs a space where programs differ in sequential depth, for example an unrolled formulation
(k positions, more variables, one pass) competing with an iterated one (1-bit state, k steps), so
that a formulation can trade depth for variables. No proxy is used here.


## Factorization over F2 and F4 (factor.py, results/func_cost.json) -- CORRECTED

A bug was found and fixed in the polynomial divisor: it dropped the constant term of the linear form,
so factors like (a+1) were never found and factor counts came out too high. Corrected counts below.
Every number in this section is post-fix; the earlier figures (217/33/4) are wrong.

Every ANF in this space is multilinear: no variable appears with exponent greater than 1. So
x^3 + y^3 never appears as a program description, there is no cube to factor and no depth to unroll.

Factor counts over F2: 2 functions with none, 198 with one, 48 with two, 8 with three. Over F4
identical, zero differences. Derivation: if a multilinear F2 polynomial had an F4-linear factor not
defined over F2, its Frobenius conjugate would divide it too, and the product would carry a squared
variable, which a multilinear polynomial cannot have.

    monomial key (current)      3 + 3k, k monomials named                 mean 15.0 bits
    F2 factor key (as specified) deg + r2, 1 bit per F2 element           mean  3.7 bits
    F4 factor key (as specified) 2(deg + r4), 2 bits per F4 element       mean  7.4 bits
    factored, identity charged  sum over factors of 3 + 3|support|        mean 16.0 bits

The F2 key changes the cheapest program in 37 of 57 domains, saving 606 bits in total, 6.95 bits
mean program against 25.05. The F4 key never wins: same factor count, double price.

The F2 key is not a code. Only 8 distinct (degree, factor-count) descriptions exist for the 256
functions, and the largest class holds 96 functions sharing one description. A mean length of 3.7
bits cannot distinguish 256 objects, which needs 8. Naming one linear factor costs log2(14) = 3.8
bits while the coefficient encoding charges 2. So the 606 bits are uncharged, not saved. Charge the
support and the factored form costs 26.0 bits against 25.1, better on 1 of 256 functions.

Sharpest illustration: for xor the F2 key's winner is (f = s+1, g = a^b, s0=0), a program whose state
bit flips every position and does nothing, at 5 bits against 13 for the honest (f=0, g=a^b).

## Unrolled space: the factored-form witness (unrolled.py, results/U.json, U_synth.json)

A program is a sequence of k=8 per-position transitions drawn from a stated 8-kind alphabet
(carry, borrow, no-state, and, or, hold, flip, constant-zero). Space 2 x 8^8 = 33.5M programs.

Costs, both encodings complete, nothing free:
  expanded  3 bits per position (one of 8 kinds) + 1 bit for s0            = 25 bits
  factored  the sequence written as a period-p pattern repeated k/p times,
            3p bits for the pattern + ceil(log2(k/p)) bits for the repeat
            count + 1 bit for s0.  p=1 -> 7, p=2 -> 9, p=4 -> 14, p=8 -> 25.

MITM split: first half = 8^4 sequences forward from s0, second half = 8^4 sequences, joined on the
middle state s4 (one bit, so the join is a per-example compatibility check on two masks). Both
halves and the alphabet are documented in unrolled.py. 8192 half-programs per side instead of 33.5M.

Results, every program verified exact on held-out data:

    domain              period   factored   expanded   gain   found by
    add, sub, xor,
    and, or, xnor           1        7         25      +18    direct p=1
    synthetic carry/borrow  2        9         25      +16    direct p=2
    synthetic two-two       4       14         25      +11    direct p=4
    synthetic last differs  8       25         25       +0    mitm
    synthetic irregular     8       25         25       +0    mitm

So the witness exists: a factored form is strictly shorter, by 18 bits, on every domain whose rule
is the same at every position, and it is exact on held-out data rather than sample-fitted. The
factor structure that makes the difference is the period: one transition repeated eight times is
written once plus a repeat count.

Two honest limits. First, this is word factorization (the primitive root of the word), not
polynomial factorization over F2 or F4: the algebraic content of x^3+y^3 = (x+y)(x^2+xy+y^2) is not
present in a sequence of transitions. It is the free-monoid analogue of the same principle, that a
power is cheaper written as a power. Second, the gain vanishes when the rule genuinely varies by
position: the two period-8 domains have no gain at all, 25 against 25.

nand, nor and mult have no exact program in this alphabet. The alphabet is a design commitment and
those rules fall outside it.

Note on steps: every program in this space still takes exactly k=8 sequential steps, so the
step-versus-variables trap remains untestable here too. What varies between programs is the number
of distinct transitions (the period), which is a description-length variable, not a step count.


## Mixed space: folded against unrolled (mixed.py, results/M.json)

A folded program is a period-p word executed k/p times: p distinct transitions (variables), k/p loop
iterations (steps), priced 3p + ceil(log2(k/p)) + 1 bits. An unrolled program is the same word
written out: k transitions, one pass, 25 bits. The unrolled description always exists when any exact
program does; the folded one exists when the word has a period below k. Same alphabet, same MITM,
same held-out verification.

    domain     periods available   folded (vars, steps, bits)   unrolled (vars, steps, bits)   winner
    add        1                    1, 8,  7                     8, 1, 25                      folded by 18
    and        1                    1, 8,  7                     8, 1, 25                      folded by 18
    or         1                    1, 8,  7                     8, 1, 25                      folded by 18
    sub        1, 8                 1, 8,  7                     8, 1, 25                      folded by 18
    xnor       1, 8                 1, 8,  7                     8, 1, 25                      folded by 18
    xor        1, 2, 4              1, 8,  7                     8, 1, 25                      folded by 18
    synth_p2   2, 8                 2, 4,  9                     8, 1, 25                      folded by 16
    synth_p4   4, 8                 4, 2, 14                     8, 1, 25                      folded by 11
    synth_p8   8                    8, 1, 25                     8, 1, 25                      tie
    nand, nor, mult                 no exact program in the alphabet

The trap cell exists and is populated. In every row with a choice, the formulation with fewer steps
(the unrolled one, one pass) has more variables and costs more bits; the formulation with fewer
variables has more steps and wins on bits. xor is the clearest instance because three formulations
are exact: 1 variable with 8 iterations at 7 bits, 2 variables with 4 iterations at 9 bits, 4
variables with 2 iterations at 14 bits, and the unrolled 8 variables with 1 pass at 25 bits.

The case he predicts should not exist, a domain where the cheaper-bits answer has more variables
than the cheaper-steps answer and loses on J, does not occur in any of the 12 domains. It cannot
occur here, and the reason is structural rather than empirical: folded cost 3p + ceil(log2(k/p)) + 1
is strictly increasing in p and the variable count is exactly p, so fewest variables and fewest bits
are the same objective in this space by construction. The space can confirm his claim but cannot
falsify it, which is a weaker result than an empirical confirmation and should be read that way.

Alphabet gaps, unchanged and not widened: nand, nor and mult have no exact program in the 8-kind
alphabet.


## Arithmetic space over F_7: the identity as the join (arith.py, norm.py, results/A7.json)

PRIMITIVE SET, stated first because it decides the answer. Every number below is priced with:
  E  field element                                 log2 7   = 2.807 bits
  M  monomial token, one of 10 of degree <= 3       log2 10  = 3.322 bits
  F  factor marker (linear / quadratic / cubic)     log2 3   = 1.585 bits
  N  norm symbol N(a + b*omega) = a^2 - a*b + b^2   1.585 bits, argument charged as elements
A term costs E + M. A factor costs F + terms x (E + M). A homogeneous quadratic factor that is a
scalar multiple of a norm is priced N + (nonzero coefficients of a and b) x E + (E if the scalar is
not 1), and is used only when that is cheaper than splitting it into linear factors.

Four encoding decisions have now decided four answers in this work, and each one is recorded with its
number: the distortion ratio, the gzip V proxy, the factor-count key, and this primitive set.

7 = 1 mod 3, so cube roots of unity exist in F_7 (2 and 4). Polynomials in x,y of degree <= 3. The
MITM join condition is the identity itself: pairs (A,B) with A + B = 0, so the number of projective
matches is the number of linear factors.

    k   projective matches   irreducible factors   linear factors
    1          1                     1                  1
    2          0                     1                  0
    3          3                     3                  3
    4          0                     1                  0
    5          1                     2                  1
    6          0                     1                  0

Matches equal linear factors for every k. The number of joins is the number of factors, and the
factorization is the solution set of the identity.

COSTS, binomials, with and without the norm primitive:

    domain     expanded   factored w/o N   factored w/ N   gain w/ N
    x+y          12.26        13.84            13.84         -1.58
    x^2+y^2      12.26        13.84            13.84         -1.58
    x^3+y^3      12.26        41.53            21.04         -8.78
    x^4+y^4      12.26        13.84            13.84         -1.58
    x^5+y^5      12.26        46.07            46.07        -33.82
    x^6+y^6      12.26        13.84            13.84         -1.58

x^3+y^3 factored with the norm is (x + 4y) at 13.84 bits plus one norm at 7.2 bits, total 21.04. The
norm closes 20.5 of the 29.3-bit gap and does not close it: the expanded form is still 8.78 bits
cheaper. An outside estimate of 24.9 bits for this case was higher than the measured 21.04.

On a random sample the norm changes nothing: over 20,000 degree<=3 polynomials the factored form is
cheaper in 231 of them (1.2%) both with and without the primitive, and the mean factored cost is
54.02 bits either way. The reason is measured, not assumed: in a 3,000-polynomial sample, 2,935 are
irreducible, 61 have two factors and 4 have three, so almost nothing presents a quadratic factor for
the norm to price. And the primitive is not universal: only 36 of the 57 projective homogeneous
quadratic classes over F_7 are norm forms.

So the answer to the user's question is that resolving the expression into the quadratic form in
omega does not make the sum-of-powers identity cheaper than its expanded form, because a two-term sum
is already the shortest description and the norm, though genuinely one object, still costs a token
plus two coefficients against a term that costs one element plus one token.

## Node-count language: + and x only (nodes.py)

Language restricted to + and x over F_7: no power token, no norm symbol. x^3 is written x*x*x in both
forms, so both pay the same penalty for losing the power. An expression is a tree; leaves are
variables or field elements, internal nodes are + or x. Cost = nodes x log2(11) = 3.459 bits per node,
with the alphabet {x, y, +, x, 0..6}. The node count itself is reported because it depends on no
pricing choice at all. Expansion and factoring are the two directions of the distributive law, so the
comparison is between the expanded tree and the factored tree at every grouping level, with the
one-group (fully expanded) case excluded from the factored side so the comparison is not degenerate.

    domain      expanded nodes (bits)     factored nodes (bits)      winner
    x+y              3  (10.38)                 none                  expanded only
    x^2+y^2          7  (24.22)                 none                  expanded only
    x^3+y^3         11  (38.05)                15 (51.89)             expanded by 4 nodes
    x^4+y^4         15  (51.89)                 none                  expanded only
    x^5+y^5         19  (65.73)                47 (162.59)            expanded by 28 nodes
    x^6+y^6         23  (79.57)                 none                  expanded only

x^3+y^3 factored is (x+y)(x+2y)(x+4y): 3 + 5 + 5 nodes plus two products = 15. The two coefficients
cost a multiplication each, which is why the factored tree is 15 rather than the 13 of a hand count.

Sample of 20,000 degree<=3 polynomials: the factored form is cheaper in 446 of them, 2.2%, against
231 (1.2%) under the monomial-token language. Mean expanded 47.8 nodes, mean factored 29.5 nodes,
largest gain 34 nodes (117.6 bits).

Stability across the three cost languages, which is the point of running this one:
  - The binomials do not move. Expanded wins under all three languages, and the ordering of every
    domain in that family is identical.
  - The sample does move. Of the 451 polynomials that have a factored form at all, 236 get the same
    verdict under both languages and 215 (48%) reverse it, always in the same direction: factoring
    wins under node count and loses under the monomial-token language, because the node language does
    not charge for naming which monomial is present.

So the conclusion is stable for the family the identity applies to and unstable for the rest. That is
the honest reading and it is worth more than a claim of general stability.


## Energy domain: bits are logarithmic in energy (energy.py)

Rules as given: a variable over F_7 has energy 7, a product multiplies energies, a sum adds them, bits
= log2(energy). Constants are not specified by the rule and it matters, so both readings are reported:
B charges every F_7 element energy 7, A treats constants as free (energy 1), which is the reading the
hand check implies.

    domain      expanded bits   factored bits (B)   factored bits (A)
    x+y              3.81              none                none
    x^2+y^2          6.61              none                none
    x^3+y^3          9.42             15.42               11.42
    x^4+y^4         12.23              none                none
    x^5+y^5         15.04             19.12               17.36
    x^6+y^6         17.84              none                none

x^3+y^3: 9.42 bits expanded against 11.42 factored under the free-constant reading, which is the hand
check of 9.4 against 11.4 almost exactly. Expanded wins.

Ordering across all four languages, binomials: every language says factored loses, for all six k.
That is the strongest statement in this thread and it is a property of the algebra, not of an encoding.

Ordering across all four languages, general sample: they agree on only 5 of the 451 polynomials that
have a factored form (1.1%). The energy rule says factoring loses in 437 of 451 (97%), ties in 11 and
wins in 3, while the monomial-token and norm languages say factoring wins in 228. The reason is
structural and it limits the energy rule: the distributive law preserves energy exactly when there is
no cancellation. (x+1)(y+1) has energy 64 expanded and 64 factored. Energy can therefore essentially
never prefer the factored form, and it breaks the tie only where coefficients cause cancellation,
which is where it then favours expansion. It is a rule that ranks nothing, not an independent check.

Absolute figures versus ordering: the energy numbers are much smaller than the node-count bits, 9.42
against 38.05 for x^3+y^3, because energy counts the number of possible values of the expression
rather than the size of its description. The ordering carries over for the binomials; the figures do
not, and the two should not be quoted interchangeably.

## Caveats

1. V dominates J at this scale: data terms are 0.1 to 3 bits against 3,000 to 36,000 parameter
   bits. J is 99.99% parameter code, so "transfer in bits" is a statement about the parameters
   needed on top of the first domain. Every record carries the decomposition.
2. Sub-law figures are upper bounds (see the headline).
3. Rank is not monotone for sub: ranks 16 and 32 did worse (0.921, 0.909 bit accuracy) than
   rank 8 (1.000). Every rank got the same 3,000 iterations, so this is optimisation, not capacity.
4. mult mod 2^8 is not solved exactly from scratch (0.837 bit accuracy), so its J is not comparable
   with the exact rows. It is kept because it is the one target where reuse is clearly worse than a
   fresh law, and that conclusion does not depend on exactness.

## Files and reproduction

rnn.py (model, trainer, code length), run.py (resumable stages a/t/s), summarize.py,
results/A.jsonl, results/T.jsonl, results/S.jsonl, models/A*.npy.

    python3 run.py a && python3 run.py t && python3 run.py s

Deterministic per seed. Reproduction is bit-exact provided the same log_every is used, since that
sets the early-stop granularity: A seed 0 re-runs to H 3.7519665383e-05 against the stored value.
