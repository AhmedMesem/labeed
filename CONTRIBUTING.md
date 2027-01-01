# Working in this tree

The commits are the record. Each one says what it changed, what it measured and what it dropped, and a
number is only a result when the line says what it was measured on.

## The three lines a content commit carries

    ORIGIN: standard - <reference>      where the pattern came from
    REASON: <why it worked, and whether the same reason holds here>
    DROPPED: <what of the old example did not come with it>

`.github/workflows/verify.yml` checks all three on every non-merge commit of a pull request, and a range it
cannot read is a red rather than a pass.

## Every number carries its line

A number in this tree is published with the line that printed it, the corpus or fixture it was measured
on, and the seed. A number without its line is not a result. The lines are the ones `src/bin/latent.rs`
prints, and their units are:

| field | what it is | unit |
| --- | --- | --- |
| `H` | the mean cost of predicting one bit | bit / position |
| `N` | the positions the price was taken over | position |
| `V` | the store: every weight and bias, one byte each | byte |
| `8V` | the store at eight bits a byte | bit |
| `log2M` | the choice among the states the read chose among | bit |
| `J` | `N·H + 8V + log2M` | bit |
| `pays`, `earns`, `balance` | a declaration's cost, its measured gain, and the difference | bit |
| `tail`, `cycle` | the orbit's tail and cycle, when it closes | application |

`H trained` is the weights before the byte grain is applied and `H after` is the store that is priced; the
difference between them is what the grain costs, and both are printed so that neither is a surprise.

## A declaration is measured, not asserted

A step is added by writing one `step!` declaration in `src/step.rs` and naming two functions: what it pays
and what it earns. The macro writes the module, the `STEP` line and the check, and the check refuses a
balance that is not a number. The earn is measured by ablation - the model with the step and the model
without it - so a step that does not pay for itself shows up as a negative balance rather than as a
paragraph of intent.

## The identity a commit carries

The account is `AhmedMesem`, and the addresses that are the account are `ahmedabdulrasul777@gmail.com`,
`54547158+AhmedMesem@users.noreply.github.com` and `ahmedmesem@users.noreply.github.com`. Any other author
is a red: `agent@instinct.local`, `agent@instinct.com` and `ahmed@mesem.dev` are banned by name, and the
job that checks them is a job of its own because a required status check has to be reported by a job.

## The corpus is not in this tree

`.gitignore` says why: the text is the owner's file and a repository that grows by a book is a repository
nobody can clone twice. `TEXT` names it; a path that is not there is a run with no text and not a run on a
default. The one text in the repository is `tests/line/text.txt`, a fixture, and the suite reads it.
