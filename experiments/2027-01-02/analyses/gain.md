# How far a perturbation grows through the stack, and what the norm does to it

**Regime, on the same line as the numbers: one checkpoint, `corpus/ckpt-a.txt` at step 1350, Pride and Prejudice,
held `corpus/held.txt`, four sampled windows of 64 tokens, direction the held text's own bytes as signs and
normalised so `||dx||` is exactly the epsilon printed on each line.** One model on one text; nothing here is a law.

Artifact: `src/bin/gain.rs`, `LOAD=corpus/ckpt-a.txt ./target/release/gain`.

## What is measured

`x` and `x + eps·u` are run through the same model and the distance between them is taken at each block. **The
state is the residual stream** - the block's `mid`, after the attention write and before the second norm - because
a sequence of *normalised* states measures the norm's rescaling rather than the dynamics, and in the norm-off arm
its first transition would be the identity by construction. That choice is the difference between a measurement and
an artefact; the first version of this run used the normalised states and is not reported.

`gains` are `||Δs_l|| / ||Δs_{l-1}||` per block. `cumulative` is their product. `input to final state` is
`||Δx_f|| / ||Δx||` over the whole stack, and it is a separate column because the final state is normalised and the
per-block product is not.

## The numbers

    LAYER|baseline|epsilon 1e-4|gains 0.3642 2.3186|geometric mean 0.9190|cumulative 8.4447e-1|input to final state 4.8365
    LAYER|baseline|epsilon 1e-3|gains 0.3642 2.3186|geometric mean 0.9190|cumulative 8.4447e-1|input to final state 4.8368
    LAYER|baseline|epsilon 1e-2|gains 0.3642 2.3188|geometric mean 0.9189|cumulative 8.4446e-1|input to final state 4.8395

    LAYER|norm off|epsilon 1e-4|gains 1.0159 0.9898|geometric mean 1.0027|cumulative 1.0055e0|input to final state 1.0000
    LAYER|norm off|epsilon 1e-3|gains 1.0159 0.9898|geometric mean 1.0027|cumulative 1.0055e0|input to final state 1.0000
    LAYER|norm off|epsilon 1e-2|gains 1.0159 0.9898|geometric mean 1.0027|cumulative 1.0055e0|input to final state 1.0000

    LAYER|activation identity|epsilon 1e-4|gains 0.2138 3.8499|geometric mean 0.9073|cumulative 8.2323e-1|input to final state 2.9945
    LAYER|activation identity|epsilon 1e-3|gains 0.2138 3.8499|geometric mean 0.9073|cumulative 8.2322e-1|input to final state 2.9945
    LAYER|activation identity|epsilon 1e-2|gains 0.2138 3.8501|geometric mean 0.9072|cumulative 8.2304e-1|input to final state 2.9953

    LAYER|softmax frozen|epsilon 1e-4|gains 0.4056 2.1724|geometric mean 0.9387|cumulative 8.8110e-1|input to final state 4.8663
    LAYER|softmax frozen|epsilon 1e-3|gains 0.4056 2.1724|geometric mean 0.9387|cumulative 8.8109e-1|input to final state 4.8663
    LAYER|softmax frozen|epsilon 1e-2|gains 0.4055 2.1726|geometric mean 0.9386|cumulative 8.8104e-1|input to final state 4.8667

The three epsilons agree to four decimal places, so the gains are a property of the map and not of the step size.

## The hypothesis this was run to test, and the answer

The hypothesis was that **LayerNorm is a contraction** - it divides by the row's own scale, so it pulls every state
back to a fixed norm - and that this is the mechanism behind the norm's 411,981 bits of `J`: remove it and the map
would amplify instead of contracting, letting the effective temperature wander.

**It does not hold, and the measurement says the opposite.** With the norm in place the stack amplifies end to end:
`input to final state` is 4.84, against 1.0000 with the norm off. Removing the norm leaves a map that is
gain-neutral to four decimal places. So the norm is not what keeps the forward pass from being scale-unstable; the
norm is the source of the amplification, because it rescales by the row's own norm, and a small absolute
perturbation on a state of small norm becomes a large relative one.

The per-block product tells a smaller story in the other direction: 0.844 with the norm and 1.005 without, so
between blocks the baseline is very mildly contracting while the norm-off model is neutral. The two columns are
not in conflict - the per-block product excludes the final normalisation and the end-to-end column includes it -
and the amplification lives in the norm, which is why the end-to-end number is the one that answers the question.

**The controls.** The two arms that do not touch the norm leave the end-to-end gain essentially where it was
(4.8663 for the frozen softmax against 4.8365 for the baseline, a 0.6 percent difference) and move the per-block
product by less (0.881 against 0.844). The activation ablation is the one that moves both (2.9945 end to end), which
is consistent with the activation being inside the block rather than at its boundaries. So the norm is isolated as
the cause of the end-to-end amplification and the other two are not.

## Gain against `H`, the four arms side by side

Both columns are from the same checkpoint and the same held text. `H` is from `src/bin/nonlinear.rs`, the gain from
`src/bin/gain.rs`, both at `epsilon 1e-4` where the gain is flat across the three epsilons tried.

    arm                 end-to-end gain   H          top-1
    softmax frozen      4.8663            0.406904   0.342770
    baseline            4.8365            0.381986   0.377961
    activation identity 2.9945            0.469073   0.302937
    norm off            1.0000            0.897127   0.039793

**The ordering matches at the ends and not in the middle.** The lowest gain by a wide margin is the norm-off arm
(1.0000) and it is also by a wide margin the flattest distribution (`H` 0.897127); the next lowest gain (2.9945) is
the next flattest (0.469073). But the two highest gains are 0.6 percent apart (4.8663 against 4.8365) while their
`H` differs by 6.5 percent (0.406904 against 0.381986), and the arm with the *higher* gain is the one with the
*flatter* distribution. So the gain orders these four arms coarsely and does not order the top two at all: **gain is
not a sufficient statistic for `H`**, and nothing here should be read as "gain sets the temperature" as a law. What
the four arms do support is the weaker, measured statement: removing the normalisation drops the end-to-end gain to
1.0000 and flattens the distribution further than any other arm, which is the direction the mechanism predicts.

**The corrected mechanism, beside the falsification and not instead of it.** The norm supplies the gain; the gain
sets the logit spread; the logit spread sets the effective temperature; removing the norm drops the gain to 1.0000,
which flattens the distribution. That chain is consistent with the ablation's 411,981 bits and does not need the
contraction story. It is offered as an explanation and not as a measurement: the measured facts are the gain
column, the `H` column, and the ordering statement above, on one checkpoint at step 1350.

**What this does to the earlier explanation.** The temperature reading in `nonlinearity.md` - that the norm fixes
the scale the softmax's sharpness depends on - survives, but the stronger claim that the norm is a *contraction*
does not, and the numbers say it is the opposite. The 411,981 bits stand as measured; the mechanism offered for
them in this file is the one that survived, and the contraction story is recorded here as falsified rather than
quietly dropped.

## What was not measured

- Two layers, one checkpoint. A deeper stack could have a different balance between the per-block contraction and
  the final amplification, and nothing here says which way.
- One direction (`u` from the held text's bytes). The gain is a norm ratio; a direction that happens to lie near a
  singular vector of the stack's Jacobian would show a larger one.
- No layer-wise Jacobian spectrum: these are gains along one direction, not the largest singular value.
