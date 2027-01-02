# experiments/2027-01-02 -- domain transfer in bits: N -> Z, mod n -> mod 2n

Everything that produced a number on 2 January 2027, in one archive. Companion document:
`LAWS_2027-01-02.md` (nineteen numbered statements, each with formula, artifact, measured value,
conditions, and a MEASURED / DERIVED / STATED marking). This file is the map from each artifact to
the law entries it supports and the command that reproduces its numbers.

Every number here is priced by a local implementation, using the cost convention of LAWS.md line 1:
**J counts a program's description length in bits, plus its runtime in bits at the stated per-step
rate.** No number is a measurement of a physical system, a pretrained model, or a corpus. Every
script states its primitive set (alphabet, element price, monomial token) in its module docstring,
because in this family the primitive set decides the answer.

## Status legend

- **MEASURED** -- the stored JSON is the record of an exhaustive or bit-exact computation that a
  script in this archive regenerates.
- **DERIVED** -- read off an enumerated set that a script produces; the derivation is stated in the
  script or the README section.
- **STATED** -- a claim or a cost model with no measurement behind it. Never presented as a run.

## Reproduction

All scripts run with `python3` from this directory (numpy only). Determinism is per seed, and
bit-exact only if the same `log_every` is used, since that sets early-stop granularity: stage `a`,
seed 0, re-runs to H = 3.7519665383e-05 against the stored value.

    python3 run.py a && python3 run.py t && python3 run.py s     # learner, all stages
    python3 classify.py                                           # C.jsonl
    python3 grammar.py                                            # G.json
    python3 loop.py && python3 analyse.py                         # L.json
    python3 prior.py                                              # P.json (precursor of loop.py)
    python3 stream.py                                             # S_stream.json
    python3 orders.py                                             # O.json, S_stream.json
    python3 unrolled.py                                           # U.json
    python3 mixed.py                                              # M.json
    python3 arith.py                                              # prints L4 table
    python3 arith_a7.py                                           # A7.json, exits nonzero on mismatch
    python3 factor.py                                             # validates the divisor on x^3+y^3
    python3 func_cost.py                                          # func_cost.json, exits nonzero on mismatch
    python3 norm.py ; python3 nodes.py ; python3 energy.py        # print-only, no result file

The two scripts marked "exits nonzero on mismatch" re-derive their stored JSON and compare it
against the file already in `results/`, so a re-run is a reproducibility check, not a fresh
measurement.

## Artifacts, by law

| Artifact | Produces | Supports | Status |
|---|---|---|---|
| `rnn.py`, `run.py` (stages a/t) | `results/A.jsonl`, `results/T.jsonl`, `models/A*.npy` | L9 (transfer: same rule 0 params, new parameter free, new rule graded), L10 (fine-tuning buys ~0 because J charges every parameter) | MEASURED |
| `run.py` (stage s) | `results/S.jsonl` (48 records) | the steps-versus-J grid: J flat in steps across 1..8 inner steps | MEASURED |
| `summarize.py` | reads `A.jsonl` | per-seed spread for the absolute J values | DERIVED |
| `train2.py`, `dl.py`, `tasks.py`, `pilot.py` | -- | trainer, data and domain definitions imported by the above; `pilot.py` is the pre-run sanity check | STATED |
| `classify.py` | `results/C.jsonl` | L12 (J has no encoder term, so a re-encoding scores as free transfer; open decision) | MEASURED |
| `grammar.py` | `results/G.json` | L11 (rule level vs network level are different measurements); exhaustive over 131,072 one-bit-state programs | MEASURED |
| `loop.py`, `analyse.py` | `results/L.json` | L13 (prior break-even = prior cost / per-domain saving) | MEASURED |
| `prior.py` | `results/P.json` | precursor of `loop.py`; superseded, kept for the record | MEASURED |
| `stream.py` | `results/S_stream.json` | L14 (recognition dominates, near transfer small, unrelated zero) | MEASURED |
| `orders.py` | `results/O.json` | L14, L15 (similarity-first is the usable search order; variable count is not) | MEASURED |
| `unrolled.py` | `results/U.json` | L7-L8 (word factorization: period-p pattern vs expanded, 8-kind alphabet, k=8, MITM join on s4) | MEASURED |
| `mixed.py` | `results/M.json` | L7-L8 (folded against unrolled in one space; 13 domains, every program held-out exact) | MEASURED |
| `arith.py` | prints the L4 table | L3, L4, L17 (2.807 bits per F_7 element) | MEASURED |
| `arith_a7.py` | `results/A7.json` | L4 (factor count = number of MITM joins on x^k+y^k=0), L3 (identity cheaper expanded under all four cost languages) | MEASURED |
| `factor.py` | validates on x^3+y^3, imports for the next line | L5, L6 | MEASURED |
| `func_cost.py` | `results/func_cost.json` | L5 (a factor count is not a code: 8 distinct descriptions for 256 functions, largest class 96, mean 3.7 bits < 8), L6 (ANF multilinear; F_2 and F_4 factor counts identical on all 256) | MEASURED |
| `norm.py` | prints | L3, L17 (element / monomial / marker prices across the four cost languages) | MEASURED |
| `nodes.py` | prints | L1, L3 (tree-node count over {x, y, +, x, 0..6}) | MEASURED |
| `energy.py` | prints | L1, L2, L3 (bits logarithmic in energy; the energy rule is a floor, invariant under distributivity, so it cannot rank expanded against factored) | MEASURED |
| `results/*.jsonl` | -- | the raw per-seed, per-domain records; means in `README.md` are computed from these | MEASURED |
| `cache/dom_*.json` (57), `cache/*.json` | -- | enumerated per-domain program sets behind the variables-versus-bits comparison and the three search orders | MEASURED |
| `models/A*.npy` (30 files) | -- | trained weights for stage A, seeds 0-5, so a transfer run need not retrain | MEASURED |
| `README.md` | -- | the narrative: every section names its script and result file | -- |
| `LAWS_2027-01-02.md` (archive root) | -- | the nineteen laws, written for merge into `LAWS.md` | -- |

## Not in this archive

- **`seeds.py`, `prune.py`, `prune2.py`** do not exist in this workspace. They belong to the
  sibling work on the H(V) functional form, not to this transfer experiment. Nothing here needs them.
- **`figs/`** is empty; no figure was produced today.
- **L16 (rotation costs bits in the exponent)** and **L18 (multiplication by alpha in Z[omega] costs
  log2 N(alpha) bits, units cost zero)** have no artifact, by design. They are STATED with a worked
  arithmetic check in `LAWS_2027-01-02.md` and are not measurements.
- **`results/U_synth.json`** (the five synthetic sequences in the unrolled space: p1 carry,
  p2 carry/borrow, p4 two-two, p8 last differs, p8 irregular) was produced by an inline command
  driving `unrolled.search_factored` and `unrolled.mitm`, not by a saved script. The JSON is the
  record; the search functions it used are all in `unrolled.py`, and the `true_seq` field of each
  record states the target sequence the search was asked to find. Treat it as MEASURED but not
  re-derivable by a single command from this archive alone.

## Corrections recorded today, which supersede numbers circulated earlier

1. A sign error in the code-length computation, caught before it was reported.
2. The polynomial divisor in `factor.py` dropped the constant term of the linear form, so factors
   like (a+1) were never found. Corrected factor counts: 217 / 33 / 4 became 198 / 48 / 8; per-domain
   mean 6.89 became 6.95 bits; the F_2 key saving 607 became 606 bits. Every number in the archive
   is post-fix. The pre-fix figures are wrong and appear only in this note.
3. "Fine-tuning never gains more than 11 bits" was wrong for multiplication, where fine-tuning gains
   575.3 bits. See L10.
4. The factor-count key is not a code: 8 descriptions cannot name 256 functions. See L5.
