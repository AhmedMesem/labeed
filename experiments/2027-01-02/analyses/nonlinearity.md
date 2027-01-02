# How much of the read is in the parts that cost no bits

**Regime, on the same line as the numbers: one checkpoint, `corpus/ckpt-a.txt` at step 1350, the Pride and
Prejudice corpus, held `corpus/held.txt`, 100000 bytes, `N 799744`, `V 79795`, `J 943859.2012` at the baseline.**
This is one model on one text. The ranking below is a property of this model and is not a law: nothing here says
another checkpoint, another corpus or another depth would rank the same way.

**Why the question is worth asking.** A `gelu` and a `softmax` are functions, not a store. `J` prices the store
and `H` prices the read, so the parts of the model that bend cost nothing to describe while the linear parts are
what the description is spent on. This measures how much of the read the free parts were carrying.

Artifacts: `src/bin/nonlinear.rs` and `src/bin/linearity.rs`, both run from the repository root.

    LOAD=corpus/ckpt-a.txt ./target/release/nonlinear
    LOAD=corpus/ckpt-a.txt ./target/release/linearity

## The ablations, each its own arm, none summed

    ARM|baseline                           H 0.381986   J  943859.2012   top1 0.377961
    ARM|activation identity                H 0.469073   J 1013506.1175   top1 0.302937
    ARM|softmax frozen                     H 0.406904   J  963787.1883   top1 0.342770
    ARM|both off                           H 0.488755   J 1029246.7513   top1 0.285861
    ARM|both off and no norm               H 0.887654   J 1348264.0128   top1 0.047305
    ARM|norm off, both nonlinearities live  H 0.897127   J 1355840.1432   top1 0.039793

    DELTA|activation identity               dH 0.087087  dJ  69646.9163  dtop1 -0.075024
    DELTA|softmax frozen                    dH 0.024918  dJ  19927.9871  dtop1 -0.035191
    DELTA|both off                          dH 0.106769  dJ  85387.5502  dtop1 -0.092099
    DELTA|both off and no norm              dH 0.505668  dJ 404404.8116  dtop1 -0.330656
    DELTA|norm off, both nonlinearities live dH 0.515141  dJ 411980.9421  dtop1 -0.338168

`top1` is next-byte top-1 accuracy on the held text. **It is a diagnostic added for this experiment and is not a
metric of this tree**: no other figure here uses it, and nothing is compared against it.

**The ranking.** The norm is 411,981 bits and 33.8 points of top-1; the activation is 69,647; the softmax's
input-dependence is 19,927. The two nonlinearities asked about are the cheap ones, and the expensive one is the
normalisation, which also costs no bits to describe.

**The norm's number is the unconditional one.** 411,981 is measured with both nonlinearities live, so it is not
conditional on a degraded base. The conditional arm (`both off and no norm`) gives 404,405, 1.9 percent smaller.
The two agreeing this closely is an observation about this model, not a rule: the activation and the softmax
themselves are not additive - 0.106769 together against 0.112005 for the sum of their separate deltas - and two of
three deltas agreeing is not a claim that any of them compose.

**Top-1 collapses in both norm arms** (0.047305 and 0.039793 against 0.377961). The model does not lose precision
without its normalisation, it stops predicting. That is the case the diagnostic exists for: `H` 0.897 is large but
smooth, and 0.0398 says the output is close to the unigram distribution.

**Interpretation, not measurement.** The reading I would offer for why the norm costs the most is that it fixes the
scale the softmax's sharpness depends on, so removing it lets the effective temperature wander with the input.
That sentence is an interpretation. The measured facts are the deltas above.

## The linearity radius

`J` is the Jacobian of the last position's logits with respect to that position's input vector, `256 × 64`, taken
by central differences one input dimension at a time with step `1e-6`, over 16 sampled windows of the held text
(2,176 forward passes, printed on the line). The relative error is
`||J·dx - (f(x+dx) - f(x))|| / ||f(x+dx) - f(x)||`.

    RADIUS|norm 1e-3|relative error 0.001375     RADIUS|norm 1e-1|relative error 0.139409
    RADIUS|norm 3e-3|relative error 0.004127     RADIUS|norm 3e-1|relative error 0.367703
    RADIUS|norm 1e-2|relative error 0.013792     RADIUS|norm 1e0 |relative error 0.833426
    RADIUS|norm 3e-2|relative error 0.041625
    INSIDE|radius 3e-2|threshold 0.1

The error grows about in proportion to the step up to `1e-2` and crosses ten percent between `3e-2` and `1e-1`.

## The preimage table

A target the model actually produces at a given radius is recovered by the linear system alone and checked by a
forward pass. Ridge `3.22e-4` (a `1e-6` fraction of the mean diagonal of `J^T J`), the solution constrained to the
target radius, one sample position. `linear residual` is `||J·dx - target|| / ||target||`, which the linear system
alone achieves; `forward residual` is the same ratio measured on the model.

    PREIMAGE|radius 1e-3|solution norm 0.000994|linear residual 0.000226|forward residual 0.000588
    PREIMAGE|radius 1e-2|solution norm 0.010000|linear residual 0.002536|forward residual 0.005527
    PREIMAGE|radius 1e-1|solution norm 0.100000|linear residual 0.108835|forward residual 0.115444
    PREIMAGE|radius 3e-1|solution norm 0.300000|linear residual 0.365933|forward residual 0.456258
    PREIMAGE|radius 1e0 |solution norm 1.000000|linear residual 0.768743|forward residual 1.162197

**This is the positive result.** Inside the radius the radius measurement bounds independently (`3e-2`), a linear
solve alone recovers a target the model produces to 0.06 percent at `1e-3` and 0.55 percent at `1e-2`, and the
forward pass adds only a factor of two to three over what the linear system achieves. The preimage route is
executable in this model, not only an idea.

It fails where the radius says it should. At `1e-1` the residual crosses ten percent, and at `1e0` the linear
system cannot reach the target at all (0.769) before the model is asked. Both columns are kept so that the failure
is visibly the model's nonlinearity and not the solver's conditioning: if the linear column stayed small while the
forward column grew, the cause would be the model; here the linear column leads, which is the ridge and the
constraint limiting what the linear system can express, and the forward column is larger again.

**One sample position for the preimage table** against 16 for the radius. The radius is an average over the text;
the preimage is one point in it, and the numbers are quoted as that.

## What was not measured

- One checkpoint. No second model, no second corpus, no second depth.
- No arm was trained after ablation: every arm is the same weights with a part removed, so none of these deltas is
  the cost of training without the part.
- The activation ablation replaces `gelu` with the identity. A different replacement (a ReLU, a leaky slope) is a
  different model and is not measured here.
