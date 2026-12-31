#!/usr/bin/env bash
# tools/measure.sh — one measurement, with the leakage in front of the number.
#
#   tools/measure.sh <checkpoint.bin> <eval.txt> [train.txt]
#
# Prints one block. Every number in it carries its unit, and the leakage between the training
# text and the evaluation text is measured and printed before the run's numbers, not after.
#
# This script changes no calculation. It wraps the existing binary (`src/bin/hier.rs`) and calls
# the existing path: the env line below is the one `specs/units.md` quotes as the reference run.
#
# Environment (all optional, the reference run's values are the defaults):
#   ALPHABET_FILE  alphabet file (default: alphabet beside the corpus, see below)
#   EXTRA          extra VAR=VAL pairs appended to the run line, space separated
#   Anything in the reference line can be overridden by exporting it: D FF MAXLEN MIX ORDERS
#   SPACEWORD ESCAPE QUANT CONV LAMBDA KEYS HALLUC GROUND_D PRICE_WORDS STEPS SAY
#
# Exit codes: 2 on a missing argument or a missing file, 3 when the training text is missing or
# empty so the leakage cannot be measured, 1 when the run printed no J line.

set -euo pipefail

# --- leakage thresholds: declared here, not measured -----------------------------------------
# A warning is printed when any of the three is crossed. The numbers are a choice and are written
# as one, so a later reader can move them and know what they moved.
LCS_WARN=100          # characters
N8_SHARE_WARN=5.0     # per cent of the eval text's 8-grams that also occur in the training text
N16_SHARE_WARN=0.5    # per cent, same, at n = 16

die() { printf 'measure: %s\n' "$1" >&2; exit 2; }

[ $# -ge 2 ] || die "usage: tools/measure.sh <checkpoint.bin> <eval.txt> [train.txt]"
CKPT="$1"; EVAL="$2"; TRAIN="${3:-}"

[ -f "$CKPT" ] || die "no checkpoint at $CKPT"
[ -f "$EVAL" ] || die "no evaluation text at $EVAL"

ALPHABET_FILE="${ALPHABET_FILE:-corpus/alphabet_book.txt}"
CORPUS="${CORPUS:-${TRAIN:-}}"
[ -n "$CORPUS" ] || die "no training text: pass it as the third argument or set CORPUS"

EVAL_CHARS="$(wc -c < "$EVAL" | tr -d ' ')"
TRAIN_CHARS=0
if [ -f "$CORPUS" ]; then TRAIN_CHARS="$(wc -c < "$CORPUS" | tr -d ' ')"; fi
CKPT_BYTES="$(wc -c < "$CKPT" | tr -d ' ')"

# --- 0. no training text: nothing to measure the leakage against ----------------------------
# A guard that prints 0 when it measured nothing says "no leakage" about a comparison that
# never happened, which is worse than no guard. So it says so and stops before the run.
if [ "$TRAIN_CHARS" -eq 0 ]; then
  cat <<EOF
MEASURE
  held-out        $(basename "$EVAL") — $EVAL_CHARS char, the held-out text and not trained on
  checkpoint      $(basename "$CKPT") — $CKPT_BYTES byte
  leakage         TRAIN_CHARS=0 — not measured: no training text at $CORPUS (missing or empty), so the leakage is unknown
  stopped         no evaluation number is printed: a number without a leakage measure is not a number
EOF
  exit 3
fi

# --- 1. leakage, before any number from the run ----------------------------------------------
LEAK="$(python3 - "$CORPUS" "$EVAL" <<'PY'
import sys

train_path, eval_path = sys.argv[1], sys.argv[2]
B = 131
M = (1 << 61) - 1
CAP = 256          # the longest common substring is searched up to this length

def load(p):
    with open(p, 'rb') as f:
        return f.read()

def prefix_hash(data):
    pre = [0] * (len(data) + 1)
    h = 0
    for i, c in enumerate(data):
        h = (h * B + c) % M
        pre[i + 1] = h
    return pre

def powers(n):
    p = [1] * (n + 1)
    for i in range(1, n + 1):
        p[i] = (p[i - 1] * B) % M
    return p

def longest_common_substring(train, ev, cap):
    if not train or not ev:
        return 0
    pt, pe = prefix_hash(train), prefix_hash(ev)
    pw = powers(cap + 1)

    def hashes(pre, length, upto):
        out = set()
        for i in range(0, upto - length + 1):
            out.add((pre[i + length] - pre[i] * pw[length]) % M)
        return out

    lo, hi, best = 1, min(cap, len(train), len(ev)), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        ts = hashes(pt, mid, len(train))
        found = False
        for i in range(0, len(ev) - mid + 1):
            if (pe[i + mid] - pe[i] * pw[mid]) % M in ts:
                found = True
                break
        if found:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best

def ngram_share(train, ev, n):
    if len(ev) < n or len(train) < n:
        return 0.0
    pt, pe = prefix_hash(train), prefix_hash(ev)
    pw = powers(n)
    ts = set()
    for i in range(0, len(train) - n + 1):
        ts.add((pt[i + n] - pt[i] * pw[n]) % M)
    total = 0
    hit = 0
    for i in range(0, len(ev) - n + 1):
        total += 1
        if (pe[i + n] - pe[i] * pw[n]) % M in ts:
            hit += 1
    return 100.0 * hit / total if total else 0.0

train = load(train_path)
ev = load(eval_path)
lcs = longest_common_substring(train, ev, CAP)
s8 = ngram_share(train, ev, 8)
s16 = ngram_share(train, ev, 16)
print("%d|%.2f|%.2f|%d" % (lcs, s8, s16, CAP))
PY
)" || die "the leakage measurement failed"

LCS="${LEAK%%|*}"; REST="${LEAK#*|}"; S8="${REST%%|*}"; REST="${REST#*|}"; S16="${REST%%|*}"; CAP_USED="${REST#*|}"

WARN="$(awk -v a="$LCS" -v b="$S8" -v c="$S16" -v la="$LCS_WARN" -v lb="$N8_SHARE_WARN" -v lc="$N16_SHARE_WARN" 'BEGIN { if (a+0 >= la+0 || b+0 >= lb+0 || c+0 >= lc+0) print "WARNING: leakage over the declared threshold"; }')"

# --- 2. the run, through the existing path ----------------------------------------------------
: "${D:=20}"; : "${FF:=20}"; : "${MAXLEN:=12}"; : "${MIX:=0}"; : "${ORDERS:=4}"
: "${SPACEWORD:=1}"; : "${ESCAPE:=2}"; : "${QUANT:=0}"; : "${CONV:=3}"; : "${LAMBDA:=0.9}"
: "${KEYS:=0}"; : "${HALLUC:=0}"; : "${GROUND_D:=20}"; : "${PRICE_WORDS:=2000}"
: "${STEPS:=0}"; : "${SAY:=0}"
EXTRA="${EXTRA:-}"

RUNLINE="KEYS=$KEYS HALLUC=$HALLUC GROUND_D=$GROUND_D CORPUS=$CORPUS TRAIN_CHARS=$TRAIN_CHARS ALPHABET_FILE=$ALPHABET_FILE EVAL=$EVAL EVAL_CHARS=$EVAL_CHARS D=$D FF=$FF MAXLEN=$MAXLEN MIX=$MIX ORDERS=$ORDERS SPACEWORD=$SPACEWORD STEPS=$STEPS LOAD=$CKPT SAY=$SAY ESCAPE=$ESCAPE QUANT=$QUANT PRICE_WORDS=$PRICE_WORDS CONV=$CONV LAMBDA=$LAMBDA $EXTRA"

OUT="$(env $RUNLINE cargo run --release --quiet --bin hier 2>&1)" || die "the run failed: $OUT"

JLINE="$(printf '%s\n' "$OUT" | grep '^J|' | tail -1 || true)"
LOSS="$(printf '%s\n' "$OUT" | grep '^LOSS|' | tail -1 || true)"
[ -n "$JLINE" ] || { printf '%s\n' "$OUT" >&2; die "the run printed no J line"; }

field() { printf '%s' "$1" | tr '|' '\n' | awk -v k="$2" '$1==k && NF>=2 {print $2; exit}'; }

H="$(field "$JLINE" H)"; N="$(field "$JLINE" N)"; K="$(field "$JLINE" k)"
V="$(field "$JLINE" V)"; JBITS="$(field "$JLINE" J)"; LOG2N="$(field "$JLINE" log2N)"
JSTORE="$(printf '%s' "$JLINE" | tr '|' '\n' | awk '$1=="J" && $2=="store" {print $3; exit}')"

# --- 3. one block, every number with its unit -------------------------------------------------
cat <<EOF
MEASURE
  held-out        $(basename "$EVAL") — $EVAL_CHARS char, the held-out text and not trained on
  checkpoint      $(basename "$CKPT") — $CKPT_BYTES byte
  leakage         lcs $LCS char (searched to $CAP_USED) | 8-gram $S8 per cent | 16-gram $S16 per cent${WARN:+ — $WARN}
  H               $H bit / position
  N               $N position
  k               $K cell
  V               $V byte
  J               $JBITS bit
  log2 N          $LOG2N bit
  J store         $JSTORE bit (the other estimate of the model term, never added to J)
  run line        $RUNLINE
EOF
if [ -n "$LOSS" ]; then
  printf '  LOSS line       %s\n' "$LOSS"
fi
